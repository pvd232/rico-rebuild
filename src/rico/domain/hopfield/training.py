"""Metric-space encoder training and checkpoint selection for Hopfield models."""

from __future__ import annotations

import math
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
    HopfieldConstructionConfig,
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
        arrays.feature[split].nbytes + arrays.coefficient[split].nbytes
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


def rowwise_mean_correlation(
    predictions: torch.Tensor, targets: torch.Tensor
) -> float:
    """Compute mean row-wise Pearson correlation."""
    p_dev = predictions - predictions.mean(dim=1, keepdim=True)
    t_dev = targets - targets.mean(dim=1, keepdim=True)
    cov = (p_dev * t_dev).sum(dim=1)
    denom = torch.sqrt((p_dev**2).sum(dim=1) * (t_dev**2).sum(dim=1)) + 1.0e-8
    return float((cov / denom).mean().item())


def _cosine_learning_rate(
    initial_lr: float, epoch: int, total_epochs: int
) -> float:
    """Cosine learning rate decay schedule."""
    progress = epoch / max(1, total_epochs)
    return float(0.5 * initial_lr * (1.0 + math.cos(math.pi * progress)))


def train_hopfield_encoder(
    model: HopfieldEncoder,
    arrays: HopfieldArrays,
    config: HopfieldTrainingConfig,
    *,
    device: torch.device,
    record_score: ScoreRecorder,
    checkpoint_directory: Path | None = None,
) -> tuple[HopfieldEncoder, dict[str, Any], int, float, list[dict[str, Any]]]:
    """Train the Hopfield encoder on coefficient retrieval targets."""
    configure_reproducible_torch(config.seed, device)
    model = model.to(device)

    fit_features = torch.as_tensor(arrays.feature["fit"], device=device)
    fit_coeffs = torch.as_tensor(arrays.coefficient["fit"], device=device)
    tune_features = torch.as_tensor(arrays.feature["tune"], device=device)
    tune_coeffs = torch.as_tensor(arrays.coefficient["tune"], device=device)

    # Target similarity matrices
    sim_c = fit_coeffs @ fit_coeffs.T
    sim_c.fill_diagonal_(-1.0e9)
    target_dist = torch.softmax(sim_c / config.target_temperature, dim=1)

    # Denoised bank targets
    u, s, v = torch.linalg.svd(fit_coeffs)
    whitened = u[:, : config.bank_rank]
    norm_bank = functional.normalize(whitened, dim=1)
    sim_b = norm_bank @ norm_bank.T
    sim_b.fill_diagonal_(-1.0e9)
    bank_target_dist = torch.softmax(
        sim_b / config.bank_posterior_temperature, dim=1
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    best_score = -float("inf")
    best_epoch = 0
    best_state_dict: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad()

        lr = _cosine_learning_rate(config.learning_rate, epoch, config.epochs)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        emb_fit = model(fit_features)
        sim_logits = emb_fit @ emb_fit.T
        sim_logits.fill_diagonal_(-1.0e9)
        pred_dist = torch.log_softmax(
            sim_logits / config.similarity_temperature, dim=1
        )

        loss_target = functional.kl_div(
            pred_dist, target_dist, reduction="batchmean"
        )
        loss_bank = functional.kl_div(
            pred_dist, bank_target_dist, reduction="batchmean"
        )
        total_loss = (
            loss_target + config.bank_posterior_weight * loss_bank
        )

        total_loss.backward()
        optimizer.step()

        if (
            epoch % config.monitor_interval == 0
            or epoch == config.epochs
            or epoch == 1
        ):
            model.eval()
            with torch.no_grad():
                emb_fit_eval = model(fit_features)
                emb_tune_eval = model(tune_features)
                weights_tune = torch.softmax(
                    emb_tune_eval @ emb_fit_eval.T / config.similarity_temperature,
                    dim=1,
                )
                pred_tune_coeffs = weights_tune @ fit_coeffs
                tune_score = rowwise_mean_correlation(
                    pred_tune_coeffs, tune_coeffs
                )

            record_score(tune_score, epoch=epoch)
            history.append(
                {
                    "epoch": epoch,
                    "tune_score": tune_score,
                    "loss": float(total_loss.item()),
                }
            )

            if tune_score > best_score:
                best_score = tune_score
                best_epoch = epoch
                best_state_dict = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }

    if best_state_dict:
        model.load_state_dict(best_state_dict)
    model.eval()

    summary = {
        "best_epoch": best_epoch,
        "best_tune_score": best_score,
        "final_epochs": config.epochs,
    }
    return model, summary, best_epoch, best_score, history


# Legacy alias
train_v1938_encoder = train_hopfield_encoder
