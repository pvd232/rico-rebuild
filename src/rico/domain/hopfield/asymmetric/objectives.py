"""Define the scalar objective separately from key features and evaluation policy.

All losses use FIT donor values. TUNE references can be evaluated and differentiated
for diagnostics but must never be passed to an optimizer. Each reduction is a mean
across perturbations; squared-error losses also average across their coordinates.
"""

from __future__ import annotations

from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor
from torch.nn import functional as F

from .retrieval import calibrated_weights


class LossWeights(BaseModel):
    """Bind each named scalar to its coefficient in one immutable objective."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    donor_kl: float = Field(
        default=1.0,
        ge=0,
        description="Weight of response-neighborhood KL against the fixed teacher.",
    )
    coefficient_mse: float = Field(
        default=0.0,
        ge=0,
        description="Weight of raw observed-effect coordinate reconstruction MSE.",
    )
    matched_gene_mse: float = Field(
        default=0.0,
        ge=0,
        description="Weight of matched-delta gene MSE using training-temperature weights.",
    )
    global_correlation: float = Field(
        default=0.0,
        ge=0,
        description="Weight of one minus global-delta Pearson using training-temperature weights.",
    )
    deployment_correlation: float = Field(
        default=0.0,
        ge=0,
        description="Weight of one minus global-delta Pearson using the declared calibrated policy.",
    )


def row_correlation(left: Tensor, right: Tensor) -> Tensor:
    """Return gene- or coordinate-wise Pearson correlation for each aligned row."""
    a = left - left.mean(1, keepdim=True)
    b = right - right.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-8)


def donor_reference(query: Tensor, donors: Tensor, self_exclude: bool) -> Tensor:
    """Construct the legacy observed-coordinate Pearson teacher at temperature .043."""
    with torch.no_grad():
        a = F.normalize(query - query.mean(1, keepdim=True), dim=1)
        b = F.normalize(donors - donors.mean(1, keepdim=True), dim=1)
        logits = a @ b.T / 0.043
        if self_exclude:
            if query.shape != donors.shape:
                raise ValueError("Self-exclusion requires aligned square donor axes")
            logits.fill_diagonal_(-1e9)
        if self_exclude:
            top = torch.topk(logits, k=len(query) - 1, dim=1)
            return (
                torch.zeros_like(logits)
                .scatter(1, top.indices, top.values.softmax(1))
                .detach()
            )
        return logits.softmax(1).detach()


def loss_terms(
    similarity: Tensor,
    reference: Tensor,
    data: dict[str, Any],
    split: str,
    policy: dict[str, Any],
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
    """Return differentiable scalars, tensor boundaries, and same-state metrics.

    The calibrated maximum similarity is computed only after masking self donors.
    Teacher terms and decoded losses remain separate even when their weights are zero.
    """
    if split not in ("fit", "tune"):
        raise ValueError("Training diagnostics accept FIT or TUNE, never HOLD")
    masked = similarity.clone()
    if split == "fit":
        diagonal = torch.eye(
            len(similarity), device=similarity.device, dtype=torch.bool
        )
        masked = similarity.masked_fill(diagonal, -1e9)
    temperature = float(data.get("training_temperature", 0.041))
    if not 0 < temperature <= 2:
        raise ValueError("Invalid training temperature")
    log_probability = F.log_softmax(masked / temperature, dim=1)
    probability = log_probability.exp()
    deployment_probability = calibrated_weights(masked, policy)
    coefficients = probability @ data["coefficient_fit"]
    matched = probability @ data["values"]
    global_delta = matched + data["shift_" + split]
    deployed = deployment_probability @ data["values"] + data["shift_" + split]
    coordinate_errors = (coefficients - data["coefficient_" + split]).square()
    terms = {
        "donor_kl": F.kl_div(log_probability, reference, reduction="batchmean"),
        "coefficient_mse": coordinate_errors.mean(),
        "matched_gene_mse": (matched - data["matched_" + split]).square().mean(),
        "global_correlation": 1
        - row_correlation(global_delta, data["truth_" + split]).mean(),
        "deployment_correlation": 1
        - row_correlation(deployed, data["truth_" + split]).mean(),
    }
    query_weights = data.get("row_loss_weights_" + split)
    if query_weights is not None:
        if (
            query_weights.shape != (len(similarity),)
            or not bool(torch.isfinite(query_weights).all())
            or not bool((query_weights > 0).all())
        ):
            raise ValueError("Query loss weights must be positive finite aligned rows")
        q = query_weights.detach() / query_weights.detach().mean()
        terms = {
            "donor_kl": (
                q * F.kl_div(log_probability, reference, reduction="none").sum(1)
            ).mean(),
            "coefficient_mse": (q * coordinate_errors.mean(1)).mean(),
            "matched_gene_mse": (
                q * (matched - data["matched_" + split]).square().mean(1)
            ).mean(),
            "global_correlation": (
                q * (1 - row_correlation(global_delta, data["truth_" + split]))
            ).mean(),
            "deployment_correlation": (
                q * (1 - row_correlation(deployed, data["truth_" + split]))
            ).mean(),
        }
    nodes = {
        "similarity": similarity,
        "masked_similarity": masked,
        "log_probability": log_probability,
        "probability": probability,
        "deployment_probability": deployment_probability,
        "predicted_coefficient": coefficients,
        "predicted_matched_delta": matched,
        "predicted_global_delta": global_delta,
        "predicted_deployment_delta": deployed,
    }
    metrics = {
        "training_global_PD": row_correlation(
            global_delta, data["truth_" + split]
        ).mean()
        if query_weights is not None
        else 1 - terms["global_correlation"],
        "deployment_global_PD": row_correlation(deployed, data["truth_" + split]).mean()
        if query_weights is not None
        else 1 - terms["deployment_correlation"],
        "training_matched_PD": row_correlation(
            matched, data["matched_" + split]
        ).mean(),
        "deployment_global_MSE": (deployed - data["truth_" + split]).square().mean(),
        "training_global_MSE": (global_delta - data["truth_" + split]).square().mean(),
        "donor_entropy": -(probability * log_probability).sum(1).mean(),
        "teacher_entropy": -(reference * reference.clamp_min(1e-30).log())
        .sum(1)
        .mean(),
        "coefficient_MSE_by_coordinate": coordinate_errors.mean(0),
    }
    return terms, nodes, metrics


def weighted_loss(terms: dict[str, Tensor], weights: LossWeights) -> Tensor:
    """Sum only registered active terms, retaining an exact name-to-equation map."""
    active = []
    for name, weight in weights.model_dump().items():
        if weight:
            active.append(terms[name] * weight)
    if not active:
        raise ValueError("An objective needs at least one nonzero term")
    return torch.stack(active).sum()
