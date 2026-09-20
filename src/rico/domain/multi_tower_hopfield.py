"""Domain logic and network architecture for Modular Multi-Tower Prior Hopfield."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as functional
from pydantic import Field
from torch import nn
from torch.optim.optimizer import StateDict
from viper.config import BuildConfig, DiagnosticConfig, TrainConfig

from rico.domain.hopfield import (
    CANONICAL_EVALUATOR,
    CANONICAL_SCORING_SURFACE,
    PREDICTION_TEMPERATURE,
    PREDICTION_TOPK,
    SPLITS,
    HopfieldArrays,
    HopfieldInputError,
    ResponseTargetBundleMetadata,
    _load_response_targets,
    _smooth_bank,
    _validate_response_contract,
    _validate_response_metadata_axes,
    _whitened_pca_bank,
    centered_l2,
    configure_reproducible_torch,
    rowwise_mean_correlation,
    sha256_bytes,
    sha256_file,
    topk_distribution,
)
from rico.identifiers import GeneCatalog
from rico.loss.functions import hopfield_dual_kl_loss
from rico.priors.family64 import _catalog_label_map

PRIOR_NAMES = (
    "gene_family",
    "protein_domains",
    "subcellular",
    "corum",
    "pathway_hallmark",
    "ppi_spectral",
    "joung_tfatlas",
    "ctrl_cluster_prob",
)


class MultiTowerHopfieldConstructionConfig(BuildConfig):
    """Configuration for Multi-Tower Hopfield network construction."""

    fusion_mode: Literal["hierarchical", "joint", "flat"] = Field(
        default="hierarchical",
        description="Multi-modal prior fusion strategy.",
    )
    seed: int = Field(default=123_457, description="Random seed applied before initialization.")
    tower_dim: int = Field(default=128, gt=0, description="Embedding dimension per prior tower.")
    tower_hidden: int = Field(default=256, gt=0, description="Hidden width per prior tower.")
    prior_latent_dim: int = Field(default=64, gt=0, description="Fused prior latent dimension.")
    encoder_hidden: int = Field(default=384, gt=0, description="Hidden width of final Hopfield encoder.")
    latent_dim: int = Field(default=128, gt=0, description="Final Hopfield retrieval key dimension.")


class MultiTowerHopfieldTrainingConfig(TrainConfig):
    """Configuration for Multi-Tower Hopfield training."""

    fusion_mode: Literal["hierarchical", "joint", "flat"] = Field(
        default="hierarchical",
        description="Multi-modal prior fusion strategy.",
    )
    seed: int = Field(default=123_457, description="Random seed fixed during training.")
    device: Literal["cpu", "cuda"] = Field(default="cpu", description="Torch compute device.")
    epochs: int = Field(default=100, gt=0, description="Number of full-batch training epochs.")
    learning_rate: float = Field(default=0.0002, gt=0.0, description="AdamW learning rate.")
    weight_decay: float = Field(default=0.001, ge=0.0, description="AdamW weight decay.")
    similarity_temperature: float = Field(default=0.041, gt=0.0, description="Temperature for attention logits.")
    target_temperature: float = Field(default=0.043, gt=0.0, description="Temperature for coefficient targets.")
    target_topk: int = Field(default=1920, gt=0, description="Top-k neighbors for utility targets.")
    bank_posterior_weight: float = Field(default=0.8, ge=0.0, description="Weight for denoised bank loss.")
    bank_posterior_topk: int = Field(default=1280, gt=0, description="Top-k neighbors for bank targets.")
    bank_posterior_temperature: float = Field(default=0.03, gt=0.0, description="Bank temperature.")
    bank_rank: int = Field(default=160, gt=0, description="Whitened PCA rank for bank.")
    bank_neighbor_count: int = Field(default=4, gt=0, description="Neighbor blend count for bank.")
    bank_neighbor_blend: float = Field(default=0.5, ge=0.0, le=1.0, description="Neighbor blend fraction.")
    monitor_interval: int = Field(default=10, gt=0, description="Epoch interval between monitor evaluations.")
    train_splits: tuple[Literal["fit"], Literal["tune"]] = Field(
        default=("fit", "tune"),
        description="Training splits.",
    )
    monitor_split: Literal["tune"] = Field(default="tune", description="Validation split for checkpoint selection.")


class MultiTowerHopfieldInferenceConfig(BuildConfig):
    """Configuration for Multi-Tower Hopfield inference."""

    device: Literal["cpu", "cuda"] = Field(default="cpu", description="Torch compute device.")
    topk: int = Field(default=PREDICTION_TOPK, gt=0, description="Retrieval top-k neighbors.")
    temperature: float = Field(default=PREDICTION_TEMPERATURE, gt=0.0, description="Softmax temperature.")


class MultiTowerHopfieldEvaluationConfig(DiagnosticConfig):
    """Configuration for Multi-Tower Hopfield canonical benchmark evaluation."""

    scoring_surface: Literal["global_control_log1p_cp10k_pearson_delta"] = Field(
        default=CANONICAL_SCORING_SURFACE,
        description="Canonical scoring surface.",
    )
    evaluator: Literal["src/rico/eval/metrics.py::pearson_delta"] = Field(
        default=CANONICAL_EVALUATOR,
        description="Scoring evaluator function.",
    )


class MultiTowerHopfieldNetwork(nn.Module):
    """Multi-Tower Prior Network coupled with Continuous Hopfield Retrieval."""

    def __init__(
        self,
        prior_dims: dict[str, int],
        core_dim: int = 83,
        tower_dim: int = 128,
        tower_hidden: int = 256,
        prior_latent_dim: int = 64,
        encoder_hidden: int = 384,
        latent_dim: int = 128,
        fusion_mode: Literal["hierarchical", "joint", "flat"] = "hierarchical",
    ) -> None:
        super().__init__()
        self.fusion_mode = fusion_mode
        self.prior_names = tuple(sorted(prior_dims.keys()))

        if fusion_mode == "flat":
            total_in = core_dim + sum(prior_dims.values())
            self.encoder = nn.Sequential(
                nn.Linear(total_in, encoder_hidden),
                nn.SiLU(),
                nn.LayerNorm(encoder_hidden),
                nn.Linear(encoder_hidden, encoder_hidden),
                nn.SiLU(),
                nn.Linear(encoder_hidden, latent_dim),
            )
            self.towers = nn.ModuleDict()
            self.prior_fusion = None
        else:
            towers = {}
            for name in self.prior_names:
                in_d = prior_dims[name]
                towers[name] = nn.Sequential(
                    nn.Linear(in_d, tower_hidden),
                    nn.SiLU(),
                    nn.LayerNorm(tower_hidden),
                    nn.Linear(tower_hidden, tower_dim),
                    nn.SiLU(),
                )
            self.towers = nn.ModuleDict(towers)
            total_towers_dim = len(self.prior_names) * tower_dim

            if fusion_mode == "hierarchical":
                self.prior_fusion = nn.Sequential(
                    nn.Linear(total_towers_dim, tower_hidden),
                    nn.SiLU(),
                    nn.LayerNorm(tower_hidden),
                    nn.Linear(tower_hidden, prior_latent_dim),
                )
                hopfield_in = core_dim + prior_latent_dim
                self.encoder = nn.Sequential(
                    nn.Linear(hopfield_in, encoder_hidden),
                    nn.SiLU(),
                    nn.LayerNorm(encoder_hidden),
                    nn.Linear(encoder_hidden, encoder_hidden),
                    nn.SiLU(),
                    nn.Linear(encoder_hidden, latent_dim),
                )
            elif fusion_mode == "joint":
                self.prior_fusion = None
                joint_in = core_dim + total_towers_dim
                self.encoder = nn.Sequential(
                    nn.Linear(joint_in, encoder_hidden),
                    nn.SiLU(),
                    nn.LayerNorm(encoder_hidden),
                    nn.Linear(encoder_hidden, encoder_hidden),
                    nn.SiLU(),
                    nn.Linear(encoder_hidden, latent_dim),
                )
            else:
                raise ValueError(f"Unknown fusion mode: {fusion_mode}")

    def encode(
        self,
        core_features: torch.Tensor,
        prior_features: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Encode core and biological priors into L2-normalized latent retrieval keys."""
        if self.fusion_mode == "flat":
            ordered_priors = [prior_features[name] for name in self.prior_names]
            concatenated = torch.cat([core_features, *ordered_priors], dim=1)
            return functional.normalize(self.encoder(concatenated), dim=1)

        tower_embeddings = [self.towers[name](prior_features[name]) for name in self.prior_names]
        concatenated_towers = torch.cat(tower_embeddings, dim=1)

        if self.fusion_mode == "hierarchical":
            assert self.prior_fusion is not None
            fused_priors = self.prior_fusion(concatenated_towers)
            combined = torch.cat([core_features, fused_priors], dim=1)
            return functional.normalize(self.encoder(combined), dim=1)

        # Joint mode
        combined = torch.cat([core_features, concatenated_towers], dim=1)
        return functional.normalize(self.encoder(combined), dim=1)

    def forward_retrieval(
        self,
        query_core: torch.Tensor,
        query_priors: dict[str, torch.Tensor],
        memory_core: torch.Tensor,
        memory_priors: dict[str, torch.Tensor],
        memory_values: torch.Tensor,
        *,
        temperature: float,
        topk: int | None = None,
        mask_self: bool = False,
        self_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute continuous Hopfield associative retrieval."""
        q_emb = self.encode(query_core, query_priors)
        m_emb = self.encode(memory_core, memory_priors)
        logits = q_emb @ m_emb.T / float(temperature)

        if mask_self:
            rows = torch.arange(query_core.shape[0], device=query_core.device)
            logits[rows, rows + self_offset] = -1.0e9

        if topk is not None and topk < logits.shape[1]:
            selected = torch.topk(logits, k=int(topk), dim=1)
            weights = torch.softmax(selected.values, dim=1)
            dense_weights = torch.zeros_like(logits)
            dense_weights.scatter_(1, selected.indices, weights)
        else:
            dense_weights = torch.softmax(logits, dim=1)

        predictions = dense_weights @ memory_values
        return predictions, dense_weights, logits


def train_multi_tower_model(
    model: MultiTowerHopfieldNetwork,
    core_features: dict[str, np.ndarray],
    prior_features: dict[str, dict[str, np.ndarray]],
    arrays: HopfieldArrays,
    config: MultiTowerHopfieldTrainingConfig,
    *,
    device: torch.device,
    checkpoint_directory: Path,
) -> tuple[MultiTowerHopfieldNetwork, list[dict[str, float]], int, dict[str, Any], StateDict]:
    """Train Multi-Tower Hopfield network using Dual KL objective."""
    configure_reproducible_torch(config.seed, device)
    model.to(device)

    # Prepare split tensors
    core_all = torch.as_tensor(
        np.concatenate([core_features[s] for s in config.train_splits], axis=0),
        device=device,
    )
    priors_all = {
        name: torch.as_tensor(
            np.concatenate([prior_features[name][s] for s in config.train_splits], axis=0),
            device=device,
        )
        for name in model.prior_names
    }
    coefficients_all = torch.as_tensor(
        np.concatenate([arrays.coefficient[s] for s in config.train_splits], axis=0),
        device=device,
    )

    core_fit = torch.as_tensor(core_features["fit"], device=device)
    priors_fit = {name: torch.as_tensor(prior_features[name]["fit"], device=device) for name in model.prior_names}
    deltas_fit = torch.as_tensor(arrays.matched_delta["fit"], device=device)

    # Precompute target utility and PCA bank
    utility = centered_l2(coefficients_all) @ centered_l2(coefficients_all).T
    utility.fill_diagonal_(-1.0e9)
    target = topk_distribution(utility, config.target_topk, config.target_temperature).detach()

    bank = _whitened_pca_bank(coefficients_all, config.bank_rank)
    bank = _smooth_bank(
        bank,
        coefficients_all,
        neighbor_count=config.bank_neighbor_count,
        blend=config.bank_neighbor_blend,
    )
    normalized_bank = centered_l2(bank)
    bank_utility = centered_l2(coefficients_all) @ normalized_bank.T
    bank_utility.fill_diagonal_(-1.0e9)
    bank_target = topk_distribution(
        bank_utility,
        config.bank_posterior_topk,
        config.bank_posterior_temperature,
    ).detach()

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

    for epoch in range(1, config.epochs + 1):
        model.train()
        pred_deltas, weights, logits = model.forward_retrieval(
            core_all,
            priors_all,
            core_all,
            priors_all,
            torch.as_tensor(
                np.concatenate([arrays.matched_delta[s] for s in config.train_splits], axis=0),
                device=device,
            ),
            temperature=config.similarity_temperature,
            mask_self=True,
        )

        pred_coeffs = weights @ coefficients_all
        pred_bank_logits = centered_l2(pred_coeffs) @ normalized_bank.T
        pred_bank_logits.fill_diagonal_(-1.0e9)

        loss = hopfield_dual_kl_loss(
            logits,
            target,
            pred_bank_logits / config.bank_posterior_temperature,
            bank_target,
            bank_weight=config.bank_posterior_weight,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        if epoch != 1 and epoch % config.monitor_interval != 0 and epoch != config.epochs:
            continue

        model.eval()
        with torch.no_grad():
            core_tune = torch.as_tensor(core_features["tune"], device=device)
            priors_tune = {name: torch.as_tensor(prior_features[name]["tune"], device=device) for name in model.prior_names}
            tune_pred_deltas, _, _ = model.forward_retrieval(
                core_tune,
                priors_tune,
                core_fit,
                priors_fit,
                deltas_fit,
                temperature=PREDICTION_TEMPERATURE,
                topk=PREDICTION_TOPK,
                mask_self=False,
            )
            tune_pred_np = tune_pred_deltas.detach().cpu().numpy().astype(np.float32)
            observed_score = rowwise_mean_correlation(
                tune_pred_np,
                arrays.matched_delta["tune"],
            )

        row = {
            "epoch": float(epoch),
            "loss": float(loss.detach().cpu()),
            "monitor_tune_correlation": float(observed_score),
        }
        history.append(row)

        checkpoint_path = checkpoint_directory / f"epoch-{epoch:03d}.pt"
        torch.save(
            {
                "schema_version": 1,
                "fusion_mode": config.fusion_mode,
                "epoch": epoch,
                "monitor_score": observed_score,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            },
            checkpoint_path,
        )

        if observed_score > best_score:
            best_score = observed_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("No checkpoint state was saved during training")

    final_optimizer_state = optimizer.state_dict()
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch, {"best_tune_correlation": best_score}, final_optimizer_state


def predict_multi_tower_hopfield(
    model: MultiTowerHopfieldNetwork,
    core_features: dict[str, np.ndarray],
    prior_features: dict[str, dict[str, np.ndarray]],
    arrays: HopfieldArrays,
    config: MultiTowerHopfieldInferenceConfig,
    *,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Execute inference across all splits using fit-only memory."""
    model.to(device)
    model.eval()

    core_fit = torch.as_tensor(core_features["fit"], device=device)
    priors_fit = {name: torch.as_tensor(prior_features[name]["fit"], device=device) for name in model.prior_names}
    deltas_fit = torch.as_tensor(arrays.matched_delta["fit"], device=device)

    predictions: dict[str, np.ndarray] = {}
    attention_diagnostics: dict[str, dict[str, float]] = {}

    for split in SPLITS:
        q_core = torch.as_tensor(core_features[split], device=device)
        q_priors = {name: torch.as_tensor(prior_features[name][split], device=device) for name in model.prior_names}

        with torch.no_grad():
            preds, weights, _ = model.forward_retrieval(
                q_core,
                q_priors,
                core_fit,
                priors_fit,
                deltas_fit,
                temperature=config.temperature,
                topk=config.topk,
                mask_self=(split == "fit"),
            )
            if split == "hold":
                preds = preds + torch.as_tensor(arrays.gene_shift["hold"], device=device)

            entropy = -(weights * torch.log(torch.clamp(weights, min=1.0e-8))).sum(dim=1)

        predictions[split] = preds.detach().cpu().numpy().astype(np.float32)
        attention_diagnostics[split] = {
            "entropy_mean": float(entropy.mean().detach().cpu()),
            "effective_support_mean": float(torch.exp(entropy).mean().detach().cpu()),
            "max_weight_mean": float(weights.max(dim=1).values.mean().detach().cpu()),
        }

    return predictions, attention_diagnostics


def load_multi_tower_hopfield_inputs(
    *,
    gene_catalog_path: Path,
    core83_path: Path,
    priors_paths: dict[str, Path],
    ctrl19_holdout_path: Path | None = None,
    response_targets_path: Path,
    response_targets_metadata_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], HopfieldArrays]:
    """Load core83 features, biological prior matrices, and response targets."""
    catalog = GeneCatalog.model_validate_json(gene_catalog_path.read_text(encoding="utf-8"))
    row_by_id = {gene.hgnc_id: index for index, gene in enumerate(catalog.genes)}
    label_map = _catalog_label_map(catalog)

    core_features: dict[str, np.ndarray] = {}
    perturbations: dict[str, np.ndarray] = {}
    with np.load(core83_path, allow_pickle=True) as archive:
        for split in SPLITS:
            suffix = "hold_proxy" if split == "hold" else split
            core_features[split] = np.asarray(archive[f"core83_{suffix}"], dtype=np.float32)
            axis_key = f"perts_{suffix}"
            if split == "hold" and axis_key not in archive.files:
                axis_key = "perts_hold"
            perturbations[split] = np.asarray(archive[axis_key]).astype(str)

    split_indices = {
        split: np.asarray([row_by_id[label_map[p.casefold()]] for p in perturbations[split]], dtype=np.int64)
        for split in SPLITS
    }

    prior_features: dict[str, dict[str, np.ndarray]] = {}
    catalog_priors = [name for name in PRIOR_NAMES if name != "ctrl_cluster_prob"]
    for name in catalog_priors:
        if name not in priors_paths:
            raise HopfieldInputError(f"Missing prior artifact path for {name}")
        with np.load(priors_paths[name], allow_pickle=True) as archive:
            matrix = np.asarray(archive["E"], dtype=np.float32)
            if matrix.shape[0] != len(catalog.genes):
                raise HopfieldInputError(
                    f"Prior {name} row count differs from GeneCatalog ({matrix.shape[0]} vs {len(catalog.genes)})"
                )

            fit_vals = matrix[split_indices["fit"]]
            mean = fit_vals.mean(axis=0, keepdims=True)
            std = np.maximum(fit_vals.std(axis=0, keepdims=True), 1.0e-6)
            prior_features[name] = {
                split: np.nan_to_num((matrix[split_indices[split]] - mean) / std).astype(np.float32)
                for split in SPLITS
            }

    if ctrl19_holdout_path is not None:
        with np.load(ctrl19_holdout_path, allow_pickle=True) as archive:
            prob_fit = np.asarray(archive["cluster_probability_fit"], dtype=np.float32)
            prob_tune = np.asarray(archive["cluster_probability_tune"], dtype=np.float32)
            prob_hold = np.asarray(archive["cluster_probability_hold"], dtype=np.float32)
            mean_p = prob_fit.mean(axis=0, keepdims=True)
            std_p = np.maximum(prob_fit.std(axis=0, keepdims=True), 1.0e-6)
            prior_features["ctrl_cluster_prob"] = {
                "fit": np.nan_to_num((prob_fit - mean_p) / std_p).astype(np.float32),
                "tune": np.nan_to_num((prob_tune - mean_p) / std_p).astype(np.float32),
                "hold": np.nan_to_num((prob_hold - mean_p) / std_p).astype(np.float32),
            }

    metadata = ResponseTargetBundleMetadata.model_validate_json(
        response_targets_metadata_path.read_text(encoding="utf-8")
    )
    if metadata.scoring_surface != CANONICAL_SCORING_SURFACE:
        raise HopfieldInputError("response target metadata names another scoring surface")

    (
        target_axes,
        coefficient,
        matched_delta,
        gene_shift,
        genes,
        response_decoder,
        response_rotation,
    ) = _load_response_targets(response_targets_path, metadata)

    _validate_response_contract(
        target_axes=target_axes,
        coefficient=coefficient,
        matched_delta=matched_delta,
        genes=genes,
        response_decoder=response_decoder,
        response_rotation=response_rotation,
    )
    _validate_response_metadata_axes(
        target_axes=target_axes,
        genes=genes,
        metadata=metadata,
    )

    source_digests = {
        "gene_catalog": sha256_file(gene_catalog_path),
        "core83": sha256_file(core83_path),
        **{f"prior_{k}": sha256_file(priors_paths[k]) for k in priors_paths},
        **({"ctrl19_holdout": sha256_file(ctrl19_holdout_path)} if ctrl19_holdout_path else {}),
        "response_targets": sha256_file(response_targets_path),
        "response_targets_metadata": sha256_file(response_targets_metadata_path),
    }
    digest_payload = json.dumps(
        {
            "target_sha256": sha256_file(response_targets_path),
            "source_digests": source_digests,
        },
        sort_keys=True,
    ).encode("utf-8")

    arrays = HopfieldArrays(
        feature=core_features,
        coefficient=coefficient,
        matched_delta=matched_delta,
        gene_shift=gene_shift,
        perturbations=perturbations,
        genes=genes,
        response_decoder=response_decoder,
        response_rotation=response_rotation,
        bundle_digest=sha256_bytes(digest_payload),
        response_target_bundle_id=metadata.bundle_id,
        source_digests=source_digests,
    )

    return core_features, prior_features, arrays

