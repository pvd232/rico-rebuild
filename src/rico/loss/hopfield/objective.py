"""FIT-only donor KL and matched-response MSE for the asymmetric encoder.

Both terms use the same self-excluding softmax at the training temperature.
KL averages over perturbations; MSE averages over perturbations and genes.
Prediction-policy selection belongs to TUNE evaluation, outside this objective.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Self

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor
from torch.nn import functional as F

if TYPE_CHECKING:
    from rico.stages.hopfield.config import Objective


class LossWeights(BaseModel):
    """Effective FIT coefficients recorded in each selected checkpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    donor_kl: float = Field(
        default=1.0,
        ge=0,
        description="Weight of donor KL against the FIT teacher. Zero disables this term.",
    )
    matched_gene_mse: float = Field(
        ge=0,
        description="Weight of matched-response MSE. Zero disables this term.",
    )

    @model_validator(mode="after")
    def require_active_term(self) -> Self:
        """A zero objective supplies no learning signal."""
        if self.donor_kl == self.matched_gene_mse == 0:
            raise ValueError("At least one loss term must be active")
        return self

    @classmethod
    def from_norms(
        cls,
        norms: dict[str, float],
        ratio: float,
        objective: Objective = "calibrated",
    ) -> Self:
        """Set the MSE gradient norm relative to KL at the reference initialization.

        Equal-gradient runs target a ratio of one regardless of the calibrated
        arm's ratio. The two single-term runs use unit weight.
        """
        if objective == "kl_only":
            return cls(donor_kl=1.0, matched_gene_mse=0.0)
        if objective == "mse_only":
            return cls(donor_kl=0.0, matched_gene_mse=1.0)
        if objective not in ("equal_gradient", "calibrated"):
            raise ValueError(f"Unknown Hopfield objective: {objective}")
        target = 1.0 if objective == "equal_gradient" else ratio
        kl, mse = norms["donor_kl"], norms["matched_gene_mse"]
        if any(not 0 < v < math.inf for v in (kl, mse, target)):
            raise ValueError(
                "Expected finite positive FIT gradient norms and target ratio"
            )
        return cls(donor_kl=1.0, matched_gene_mse=target * kl / mse)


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
