"""Stateless PyTorch loss functions for Hopfield attention and gene response prediction."""

from __future__ import annotations

import torch
import torch.nn.functional as functional


def hopfield_dual_kl_loss(
    logits: torch.Tensor,
    target_distribution: torch.Tensor,
    predicted_bank_logits: torch.Tensor,
    bank_target_distribution: torch.Tensor,
    bank_weight: float = 0.8,
) -> torch.Tensor:
    """Compute dual attention KL divergence against utility and denoised bank distributions."""
    kl_loss = functional.kl_div(
        functional.log_softmax(logits, dim=1),
        target_distribution,
        reduction="batchmean",
    )
    bank_loss = functional.kl_div(
        functional.log_softmax(predicted_bank_logits, dim=1),
        bank_target_distribution,
        reduction="batchmean",
    )
    return kl_loss + float(bank_weight) * bank_loss


def pearson_delta_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Compute differentiable negative mean row-wise Pearson correlation (1 - r)."""
    pred_centered = predictions - predictions.mean(dim=1, keepdim=True)
    targ_centered = targets - targets.mean(dim=1, keepdim=True)
    pred_norm = torch.clamp(pred_centered.norm(dim=1), min=1.0e-8)
    targ_norm = torch.clamp(targ_centered.norm(dim=1), min=1.0e-8)
    row_corr = (pred_centered * targ_centered).sum(dim=1) / (pred_norm * targ_norm)
    return 1.0 - row_corr.mean()


def cosine_similarity_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Compute negative mean cosine similarity (1 - cosine)."""
    cos_sim = functional.cosine_similarity(predictions, targets, dim=1)
    return 1.0 - cos_sim.mean()


def mse_response_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Compute standard Mean Squared Error loss."""
    return functional.mse_loss(predictions, targets)
