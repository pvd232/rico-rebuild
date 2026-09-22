"""Metric-space encoder training and checkpoint selection for Hopfield models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional

from rico.cuda_capacity import (
    HOPFIELD_RESERVE_BYTES,
    CudaCapacityCheck,
    require_cuda_capacity,
)
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.domain.hopfield.types import (
    HopfieldArrays,
    HopfieldInputError,
    HopfieldTrainingConfig,
    ScoreRecorder,
)


def resolve_device(device_name: str) -> torch.device:
    """Resolve Torch device with fallback handling."""
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise HopfieldInputError("cuda device requested but not available")
        return torch.device("cuda")
    if device_name == "mps":
        if not torch.backends.mps.is_available():
            raise HopfieldInputError("mps device requested but not available")
        return torch.device("mps")
    return torch.device("cpu")


def hopfield_training_workload_bytes(
    model: HopfieldEncoder,
    arrays: HopfieldArrays,
    config: HopfieldTrainingConfig,
) -> int:
    """Return a conservative full-batch CUDA allocation bound from actual shapes."""
    rows = sum(arrays.feature[split].shape[0] for split in config.train_splits)
    coefficient_width = arrays.coefficient[config.train_splits[0]].shape[1]
    input_bytes = sum(
        arrays.feature[split].nbytes
        + arrays.coefficient[split].nbytes
        + arrays.matched_delta[split].nbytes
        + arrays.gene_shift[split].nbytes
        for split in config.train_splits
    )
    float_bytes = np.dtype(np.float32).itemsize
    square_bytes = rows * rows * float_bytes
    coefficient_bytes = rows * coefficient_width * float_bytes
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    return int(
        input_bytes + 8 * square_bytes + 8 * coefficient_bytes + 6 * parameter_bytes
    )


def require_hopfield_training_capacity(
    model: HopfieldEncoder,
    arrays: HopfieldArrays,
    config: HopfieldTrainingConfig,
    device: torch.device,
) -> CudaCapacityCheck | None:
    """Reject an oversized Hopfield bundle before moving any tensor to CUDA."""
    if device.type != "cuda":
        return None
    return require_cuda_capacity(
        device,
        operation="Hopfield full-batch training",
        workload_bytes=hopfield_training_workload_bytes(model, arrays, config),
        reserve_bytes=HOPFIELD_RESERVE_BYTES,
    )


StateDict = dict[str, Any]


def unit_l2(value: torch.Tensor) -> torch.Tensor:
    """Return rowwise unit vectors for rotation-invariant cosine geometry."""
    return functional.normalize(value, dim=1)


def topk_distribution(
    utility: torch.Tensor, topk: int, temperature: float
) -> torch.Tensor:
    """Return the retained top-k softmax distribution for each utility row."""
    selected = torch.topk(utility, k=min(topk, utility.shape[1]), dim=1)
    masked = torch.full_like(utility, -1.0e9)
    masked.scatter_(1, selected.indices, selected.values)
    return torch.softmax(masked / float(temperature), dim=1)


def rowwise_mean_correlation(
    prediction: np.ndarray | torch.Tensor,
    truth: np.ndarray | torch.Tensor,
) -> float:
    """Return float32 mean row-wise Pearson correlation."""
    if isinstance(prediction, np.ndarray):
        predicted = torch.as_tensor(np.asarray(prediction, dtype=np.float32))
    else:
        predicted = prediction.to(dtype=torch.float32)
    if isinstance(truth, np.ndarray):
        expected = torch.as_tensor(np.asarray(truth, dtype=np.float32))
    else:
        expected = truth.to(dtype=torch.float32)

    predicted = predicted - predicted.mean(dim=1, keepdim=True)
    expected = expected - expected.mean(dim=1, keepdim=True)
    rows = (predicted * expected).sum(dim=1) / torch.clamp(
        predicted.norm(dim=1) * expected.norm(dim=1), min=1.0e-8
    )
    return float(rows.mean().detach().cpu())


def _pca_bank(memory: torch.Tensor, rank: int) -> torch.Tensor:
    """Denoise response coordinates by ordinary mean-centered truncated PCA."""
    original_device = memory.device
    value = memory.to("cpu" if original_device.type == "mps" else original_device)
    value = value.to(torch.float64)
    mean = value.mean(dim=0, keepdim=True)
    centered = value - mean
    left, singular, right = torch.linalg.svd(centered, full_matrices=False)

    # Canonicalize component signs for deterministic persisted behavior.
    pivots = right.abs().argmax(dim=1)
    rows = torch.arange(right.shape[0], device=right.device)
    signs = torch.sign(right[rows, pivots])
    signs = torch.where(signs == 0.0, torch.ones_like(signs), signs)
    left = left * signs
    right = right * signs[:, None]

    kept = min(rank, right.shape[0])
    reconstruction = (left[:, :kept] * singular[:kept]) @ right[:kept] + mean
    return reconstruction.to(
        device=original_device,
        dtype=torch.float32,
    )


def _smooth_bank(
    memory: torch.Tensor,
    coefficient_key: torch.Tensor,
    *,
    neighbor_count: int,
    blend: float,
) -> torch.Tensor:
    """Blend each denoised bank row with its nearest coefficient neighbors."""
    normalized = coefficient_key / coefficient_key.norm(dim=1, keepdim=True).clamp_min(
        1.0e-8
    )
    similarity = normalized @ normalized.T
    similarity.fill_diagonal_(-torch.inf)
    count = min(neighbor_count, max(similarity.shape[1] - 1, 1))
    neighbors = torch.topk(similarity, k=count, dim=1)
    weights = torch.softmax(neighbors.values, dim=1)
    neighbor_mean = torch.einsum("nk,nkd->nd", weights, memory[neighbors.indices])
    return (1.0 - blend) * memory + blend * neighbor_mean


def _predict_monitor_coefficients(
    model: HopfieldEncoder,
    memory_features: torch.Tensor,
    memory_coefficients: torch.Tensor,
    *,
    monitor_features: torch.Tensor,
    monitor_offset: int | None,
    config: HopfieldTrainingConfig,
) -> np.ndarray:
    """Predict only the monitor split from resident training memory."""
    with torch.no_grad():
        memory_embedding = model.encode_key(memory_features)
        if monitor_offset is None:
            query = model.encode_query(monitor_features)
        else:
            query = model.encode_query(
                memory_features[
                    monitor_offset : monitor_offset + monitor_features.shape[0]
                ]
            )
        similarity = query @ memory_embedding.T
        if monitor_offset is not None:
            rows = torch.arange(query.shape[0], device=query.device)
            similarity[rows, rows + monitor_offset] = -torch.inf
        selected = torch.topk(
            similarity,
            k=min(config.prediction_topk, similarity.shape[1]),
            dim=1,
        )
        selected_weights = torch.softmax(
            selected.values / config.similarity_temperature, dim=1
        )
        weights = torch.zeros_like(similarity)
        weights.scatter_(1, selected.indices, selected_weights)
        prediction = weights @ model.adapt_values(memory_coefficients)
    return prediction.detach().cpu().numpy().astype(np.float32)


def train_hopfield_encoder(
    model: HopfieldEncoder,
    arrays: HopfieldArrays,
    config: HopfieldTrainingConfig,
    *,
    device: torch.device,
    record_score: ScoreRecorder,
    checkpoint_directory: Path,
) -> tuple[
    HopfieldEncoder, list[dict[str, float]], torch.optim.Optimizer, int, StateDict
]:
    """Train the Hopfield encoder on coefficient retrieval targets and retain scored checkpoints."""
    configure_reproducible_torch(config.seed, device)
    model.to(device)
    features = torch.as_tensor(
        np.concatenate(
            [arrays.feature[split] for split in config.train_splits], axis=0
        ),
        device=device,
    )
    coefficients = torch.as_tensor(
        np.concatenate(
            [arrays.coefficient[split] for split in config.train_splits], axis=0
        ),
        device=device,
    )
    matched_values = torch.as_tensor(
        np.concatenate(
            [arrays.matched_delta[split] for split in config.train_splits], axis=0
        ),
        device=device,
    )
    gene_shifts = torch.as_tensor(
        np.concatenate(
            [arrays.gene_shift[split] for split in config.train_splits], axis=0
        ),
        device=device,
    )
    if config.monitor_split in config.train_splits:
        monitor_offset = sum(
            arrays.feature[split].shape[0]
            for split in config.train_splits
            if split != config.monitor_split
        )
        monitor_features = features[
            monitor_offset : monitor_offset
            + arrays.feature[config.monitor_split].shape[0]
        ]
    else:
        monitor_offset = None
        monitor_features = torch.as_tensor(
            arrays.feature[config.monitor_split],
            device=device,
        )
    utility = unit_l2(coefficients) @ unit_l2(coefficients).T
    utility.fill_diagonal_(-1.0e9)
    target = topk_distribution(
        utility, config.target_topk, config.target_temperature
    ).detach()
    bank = _pca_bank(coefficients, config.bank_rank)
    bank = _smooth_bank(
        bank,
        coefficients,
        neighbor_count=config.bank_neighbor_count,
        blend=config.bank_neighbor_blend,
    )
    normalized_bank = unit_l2(bank)
    bank_utility = unit_l2(coefficients) @ normalized_bank.T
    bank_utility.fill_diagonal_(-1.0e9)
    bank_target = topk_distribution(
        bank_utility,
        config.bank_posterior_topk,
        config.bank_posterior_temperature,
    ).detach()
    decoder = torch.as_tensor(
        arrays.response_decoder,
        device=device,
        dtype=matched_values.dtype,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        fused=device.type == "cuda",
    )
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    best_score = float("-inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    final_state: dict[str, torch.Tensor] | None = None
    final_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        query_embedding = model.encode_query(features)
        key_embedding = model.encode_key(features)
        logits = query_embedding @ key_embedding.T / config.similarity_temperature
        logits.fill_diagonal_(-1.0e9)
        weights = torch.softmax(logits, dim=1)
        adapted_coefficients = model.adapt_values(coefficients)
        predicted_coefficients = weights @ adapted_coefficients
        raw_predicted_matched = weights @ matched_values
        basis_predicted_matched = predicted_coefficients @ decoder.T
        predicted_matched = (
            (1.0 - config.gene_value_basis_weight) * raw_predicted_matched
            + config.gene_value_basis_weight * basis_predicted_matched
        )
        kl_loss = functional.kl_div(
            functional.log_softmax(logits, dim=1), target, reduction="batchmean"
        )
        predicted_bank_logits = unit_l2(predicted_coefficients) @ normalized_bank.T
        predicted_bank_logits.fill_diagonal_(-1.0e9)
        bank_loss = functional.kl_div(
            functional.log_softmax(
                predicted_bank_logits / config.bank_posterior_temperature, dim=1
            ),
            bank_target,
            reduction="batchmean",
        )
        gene_value_loss = functional.mse_loss(predicted_matched, matched_values)
        predicted_global = predicted_matched + gene_shifts
        target_global = matched_values + gene_shifts
        predicted_centered = predicted_global - predicted_global.mean(
            dim=1, keepdim=True
        )
        target_centered = target_global - target_global.mean(dim=1, keepdim=True)
        pearson_rows = (predicted_centered * target_centered).sum(dim=1) / (
            predicted_centered.norm(dim=1) * target_centered.norm(dim=1)
        ).clamp_min(1.0e-8)
        gene_pearson_loss = 1.0 - pearson_rows.mean()
        loss = (
            kl_loss
            + config.bank_posterior_weight * bank_loss
            + config.gene_value_weight * gene_value_loss
            + config.gene_pearson_weight * gene_pearson_loss
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        final_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }
        final_epoch = epoch
        if (
            epoch != 1
            and epoch % config.monitor_interval != 0
            and epoch != config.epochs
        ):
            continue
        model.eval()
        coefficient_prediction = _predict_monitor_coefficients(
            model,
            features,
            coefficients,
            monitor_features=monitor_features,
            monitor_offset=monitor_offset,
            config=config,
        )
        score = rowwise_mean_correlation(
            coefficient_prediction,
            arrays.coefficient[config.monitor_split],
        )
        measurement = record_score(score, epoch=epoch, step=epoch)
        observed_score = float(measurement.value)
        row = {
            "epoch": float(epoch),
            "loss": float(loss.detach().cpu()),
            "kl_loss": float(kl_loss.detach().cpu()),
            "bank_posterior_loss": float(bank_loss.detach().cpu()),
            "gene_value_loss": float(gene_value_loss.detach().cpu()),
            "gene_pearson_loss": float(gene_pearson_loss.detach().cpu()),
            "monitor_coeff_rowwise_mean_correlation": observed_score,
        }
        history.append(row)
        checkpoint = checkpoint_directory / f"epoch-{epoch:03d}.pt"
        torch.save(
            {
                "schema_version": 1,
                "variant_id": arrays.source_digests.get("variant_id", "canonical"),
                "bundle_digest": arrays.bundle_digest,
                "seed": config.seed,
                "epoch": epoch,
                "monitor_score": observed_score,
                "state_dict": {
                    name: value.detach().cpu()
                    for name, value in model.state_dict().items()
                },
            },
            checkpoint,
        )
        if observed_score > best_score:
            best_score = observed_score
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if config.patience is not None and epochs_no_improve >= config.patience:
                break
    if final_state is None:
        raise HopfieldInputError("training did not execute any optimization epoch")
    if config.checkpoint_selection == "final":
        accepted_state = final_state
        accepted_epoch = final_epoch
    else:
        if best_state is None:
            raise HopfieldInputError("training did not emit a scored checkpoint")
        accepted_state = best_state
        accepted_epoch = best_epoch

    final_optimizer_state = optimizer.state_dict()
    model.load_state_dict(accepted_state)
    model.eval()
    return model, history, optimizer, accepted_epoch, final_optimizer_state


# Legacy alias
train_v1938_encoder = train_hopfield_encoder
