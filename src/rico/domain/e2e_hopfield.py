"""Domain models, network architecture, and execution logic for End-to-End Hopfield."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pydantic
from pydantic import Field
import torch
from torch import nn
import torch.nn.functional as functional
from torch.optim.optimizer import StateDict
from viper.config import BuildConfig, DiagnosticConfig, TrainConfig

from rico.domain.hopfield import (
    CANONICAL_EVALUATOR,
    CANONICAL_SCORING_SURFACE,
    PREDICTION_TEMPERATURE,
    PREDICTION_TOPK,
    SPLITS,
    TRAIN_SPLITS,
    HopfieldArrays,
    _smooth_bank,
    _whitened_pca_bank,
    centered_l2,
    configure_reproducible_torch,
    load_global_control_scoring_truth,
    load_hopfield_arrays,
    resolve_device,
    rowwise_mean_correlation,
    topk_distribution,
)
from rico.losses.functions import (
    cosine_similarity_loss,
    hopfield_dual_kl_loss,
    mse_response_loss,
    pearson_delta_loss,
)


class EndToEndHopfieldConstructionConfig(BuildConfig):
    """Configuration for End-to-End Hopfield network construction."""

    seed: int = Field(default=123_457, description="Random seed applied before network initialization.")
    hidden_dim: int = Field(default=384, gt=0, description="Hidden dimension of query encoder.")
    latent_dim: int = Field(default=128, gt=0, description="Latent query/key projection dimension.")


class EndToEndHopfieldTrainingConfig(TrainConfig):
    """Configuration for End-to-End Hopfield training and checkpoint selection."""

    loss_id: Literal["hopfield_dual_kl", "pearson_delta", "cosine", "mse"] = Field(
        default="hopfield_dual_kl",
        description="Stateless loss objective used during end-to-end backpropagation.",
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


class EndToEndHopfieldInferenceConfig(BuildConfig):
    """Configuration for End-to-End Hopfield inference."""

    device: Literal["cpu", "cuda"] = Field(default="cpu", description="Torch compute device.")
    topk: int = Field(default=PREDICTION_TOPK, gt=0, description="Retrieval top-k neighbors.")
    temperature: float = Field(default=PREDICTION_TEMPERATURE, gt=0.0, description="Softmax temperature.")


class EndToEndHopfieldEvaluationConfig(DiagnosticConfig):
    """Configuration for End-to-End Hopfield canonical benchmark evaluation."""

    scoring_surface: Literal["global_control_log1p_cp10k_pearson_delta"] = Field(
        default=CANONICAL_SCORING_SURFACE,
        description="Canonical scoring surface.",
    )
    evaluator: Literal["src/rico/eval/metrics.py::pearson_delta"] = Field(
        default=CANONICAL_EVALUATOR,
        description="Scoring evaluator function.",
    )


class EndToEndHopfieldNetwork(nn.Module):
    """End-to-End Hopfield Network combining Query Encoder and Continuous Retrieval."""

    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(latent_dim)),
        )

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """Encode input features to L2-normalized latent key space."""
        return functional.normalize(self.encoder(features), dim=1)

    def forward_retrieval(
        self,
        query_features: torch.Tensor,
        memory_features: torch.Tensor,
        memory_values: torch.Tensor,
        *,
        temperature: float,
        topk: int | None = None,
        mask_self: bool = False,
        self_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perform differentiable continuous associative retrieval.

        Returns:
            (predictions, attention_weights, similarity_logits)
        """
        query_emb = self.encode(query_features)
        mem_emb = self.encode(memory_features)
        logits = query_emb @ mem_emb.T / float(temperature)

        if mask_self:
            rows = torch.arange(query_features.shape[0], device=query_features.device)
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


def train_e2e_hopfield_model(
    model: EndToEndHopfieldNetwork,
    arrays: HopfieldArrays,
    config: EndToEndHopfieldTrainingConfig,
    *,
    device: torch.device,
    checkpoint_directory: Path,
) -> tuple[EndToEndHopfieldNetwork, list[dict[str, float]], int, dict[str, Any], StateDict]:
    """Train the End-to-End Hopfield model with the specified loss function."""
    configure_reproducible_torch(config.seed, device)
    model.to(device)

    fit_features = torch.as_tensor(arrays.feature["fit"], device=device)
    fit_coefficients = torch.as_tensor(arrays.coefficient["fit"], device=device)
    fit_deltas = torch.as_tensor(arrays.matched_delta["fit"], device=device)

    all_features = torch.as_tensor(
        np.concatenate([arrays.feature[split] for split in config.train_splits], axis=0),
        device=device,
    )
    all_coefficients = torch.as_tensor(
        np.concatenate([arrays.coefficient[split] for split in config.train_splits], axis=0),
        device=device,
    )
    all_deltas = torch.as_tensor(
        np.concatenate([arrays.matched_delta[split] for split in config.train_splits], axis=0),
        device=device,
    )

    monitor_offset = arrays.feature["fit"].shape[0] if config.monitor_split == "tune" else 0
    monitor_rows = arrays.feature[config.monitor_split].shape[0]

    # Precompute coefficient targets for KL loss variant
    utility = centered_l2(all_coefficients) @ centered_l2(all_coefficients).T
    utility.fill_diagonal_(-1.0e9)
    kl_target = topk_distribution(utility, config.target_topk, config.target_temperature).detach()

    bank = _whitened_pca_bank(all_coefficients, config.bank_rank)
    bank = _smooth_bank(
        bank,
        all_coefficients,
        neighbor_count=config.bank_neighbor_count,
        blend=config.bank_neighbor_blend,
    )
    normalized_bank = centered_l2(bank)
    bank_utility = centered_l2(all_coefficients) @ normalized_bank.T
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
            all_features,
            all_features,
            all_deltas,
            temperature=config.similarity_temperature,
            mask_self=True,
            self_offset=0,
        )

        if config.loss_id == "hopfield_dual_kl":
            pred_coeffs = weights @ all_coefficients
            pred_bank_logits = centered_l2(pred_coeffs) @ normalized_bank.T
            pred_bank_logits.fill_diagonal_(-1.0e9)
            loss = hopfield_dual_kl_loss(
                logits,
                kl_target,
                pred_bank_logits / config.bank_posterior_temperature,
                bank_target,
                bank_weight=config.bank_posterior_weight,
            )
        elif config.loss_id == "pearson_delta":
            loss = pearson_delta_loss(pred_deltas, all_deltas)
        elif config.loss_id == "cosine":
            loss = cosine_similarity_loss(pred_deltas, all_deltas)
        elif config.loss_id == "mse":
            loss = mse_response_loss(pred_deltas, all_deltas)
        else:
            raise ValueError(f"Unknown loss_id: {config.loss_id}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        if epoch != 1 and epoch % config.monitor_interval != 0 and epoch != config.epochs:
            continue

        model.eval()
        with torch.no_grad():
            tune_features = torch.as_tensor(arrays.feature["tune"], device=device)
            tune_pred_deltas, _, _ = model.forward_retrieval(
                tune_features,
                fit_features,
                fit_deltas,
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
                "loss_id": config.loss_id,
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


def predict_e2e_hopfield(
    model: EndToEndHopfieldNetwork,
    arrays: HopfieldArrays,
    config: EndToEndHopfieldInferenceConfig,
    *,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Execute inference for all splits using fit-only memory."""
    model.to(device)
    model.eval()

    fit_features = torch.as_tensor(arrays.feature["fit"], device=device)
    fit_deltas = torch.as_tensor(arrays.matched_delta["fit"], device=device)

    predictions: dict[str, np.ndarray] = {}
    attention_diagnostics: dict[str, dict[str, float]] = {}

    for split in SPLITS:
        query_features = torch.as_tensor(arrays.feature[split], device=device)
        with torch.no_grad():
            preds, weights, _ = model.forward_retrieval(
                query_features,
                fit_features,
                fit_deltas,
                temperature=config.temperature,
                topk=config.topk,
                mask_self=(split == "fit"),
                self_offset=0,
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
