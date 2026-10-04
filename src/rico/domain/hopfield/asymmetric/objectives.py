"""FIT-only donor KL and matched-response MSE for the asymmetric encoder.

Both terms use the same self-excluding softmax at the training temperature.
KL averages over perturbations; MSE averages over perturbations and genes.
Prediction-policy selection belongs to TUNE evaluation, outside this objective.
"""

from __future__ import annotations

import math

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor
from torch.nn import functional as F


class LossWeights(BaseModel):
    """Positive finite coefficients for the two terms used in training."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    donor_kl: float = Field(
        default=1.0,
        gt=0,
        description="Weight of donor-distribution KL against the fixed response teacher.",
    )
    matched_gene_mse: float = Field(
        gt=0,
        description="Weight of matched-response MSE, calibrated from FIT gradient norms.",
    )


def row_correlation(left: Tensor, right: Tensor) -> Tensor:
    """Return Pearson correlation per row; constant rows contribute zero.

    The denominator floor preserves the float32 statistic used for selection.
    Inputs must have identical, nonempty row and feature axes.
    """
    if left.ndim != 2 or left.shape != right.shape or min(left.shape) == 0:
        raise ValueError("Correlation requires aligned nonempty matrices")
    a = left - left.mean(1, keepdim=True)
    b = right - right.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-8)


@torch.no_grad()
def donor_reference(coordinates: Tensor) -> Tensor:
    """Return the self-excluding FIT coordinate teacher at temperature 0.043.

    Its entropy sets the response teacher's temperature. Sorting the other
    donors before softmax preserves the original coordinate-teacher reduction.
    """
    if coordinates.ndim != 2 or coordinates.shape[0] < 2 or coordinates.shape[1] == 0:
        raise ValueError("The coordinate teacher requires at least two FIT rows")
    if coordinates.dtype not in (torch.float32, torch.float64):
        raise ValueError("FIT coordinates must use float32 or float64")
    if not bool(torch.isfinite(coordinates).all()):
        raise ValueError("FIT coordinates must be finite")
    centered = F.normalize(coordinates - coordinates.mean(1, keepdim=True), dim=1)
    logits = centered @ centered.T / 0.043
    logits.fill_diagonal_(-1e9)
    top = torch.topk(logits, k=len(coordinates) - 1, dim=1)
    return torch.zeros_like(logits).scatter(1, top.indices, top.values.softmax(1))


def loss_terms(
    similarity: Tensor,
    reference: Tensor,
    values: Tensor,
    target: Tensor,
    temperature: float,
) -> dict[str, Tensor]:
    """Compute donor KL and matched-response MSE for aligned FIT rows.

    ``similarity`` and the fixed teacher ``reference`` are N by N. Donor
    ``values`` and query ``target`` are N by G matched responses in the same
    perturbation and gene order. Self donors are masked before softmax.
    Reference rows must be probability distributions with zero self mass.
    No broadcasting, split selection, or deployment policy enters the loss.
    """
    if (
        similarity.ndim != 2
        or similarity.shape[0] < 2
        or similarity.shape[0] != similarity.shape[1]
    ):
        raise ValueError("FIT similarity must be square with at least two rows")
    if reference.shape != similarity.shape:
        raise ValueError("Teacher and FIT similarity axes must match exactly")
    if (
        values.ndim != 2
        or values.shape[0] != similarity.shape[0]
        or values.shape[1] == 0
        or target.shape != values.shape
    ):
        raise ValueError("Donor values and FIT targets must be aligned N by G matrices")
    if not math.isfinite(temperature) or not 0 < temperature <= 2:
        raise ValueError("Training temperature must be finite and in (0, 2]")
    if similarity.dtype not in (torch.float32, torch.float64):
        raise ValueError("FIT tensors must use float32 or float64")
    tensors = (similarity, reference, values, target)
    if any(
        t.dtype != similarity.dtype or t.device != similarity.device for t in tensors
    ):
        raise ValueError("FIT tensors must share dtype and device")
    if reference.requires_grad or values.requires_grad or target.requires_grad:
        raise ValueError("Teacher, donor values, and FIT targets must be fixed")
    finite = torch.stack([torch.isfinite(t).all() for t in tensors]).all()
    valid_teacher = (reference >= 0).all() & (reference.diagonal() == 0).all()
    if not bool(finite & valid_teacher) or not torch.allclose(
        reference.sum(1), torch.ones_like(reference.sum(1)), rtol=1e-5, atol=1e-6
    ):
        raise ValueError(
            "FIT tensors must be finite and teacher rows must be normalized"
        )
    diagonal = torch.eye(len(similarity), device=similarity.device, dtype=torch.bool)
    masked = similarity.masked_fill(diagonal, -1e9)
    log_probability = F.log_softmax(masked / temperature, dim=1)
    if not bool(torch.isfinite(log_probability).all()):
        raise ValueError("Training temperature produces nonfinite log probabilities")
    matched = log_probability.exp() @ values
    return {
        "donor_kl": F.kl_div(log_probability, reference, reduction="batchmean"),
        "matched_gene_mse": (matched - target).square().mean(),
    }


def weighted_loss(terms: dict[str, Tensor], weights: LossWeights) -> Tensor:
    """Sum the KL and response-MSE terms using their calibrated coefficients."""
    return torch.stack(
        (
            terms["donor_kl"] * weights.donor_kl,
            terms["matched_gene_mse"] * weights.matched_gene_mse,
        )
    ).sum()
