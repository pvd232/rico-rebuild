"""Connect the P8 routing variants to the accepted G student objective."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

from resident_gate import gate
from resident_score import reliability_weights
from rico.loss.mil.objective import ObjectiveInputs
from rico.metrics.correlation import mil_row_correlation


class P7Readout(Protocol):
    gate: Callable[[Tensor], Tensor]

    def gene_basis(self) -> Tensor: ...

    def forward_with_basis(self, rows: Tensor, basis: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class Routing:
    """Apply one factorial cell at the shared program decoder."""

    readout: P7Readout
    decoder: Callable[[Tensor, Tensor], Tensor]
    cross: bool
    dropout: bool

    def predict(
        self, coefficients: Tensor, rows: Tensor, query: Tensor, step: int | None,
    ) -> Tensor:
        activity = self.readout.forward_with_basis(rows, self.readout.gene_basis())
        value = gate(
            self.readout.gate(query), activity, cross=self.cross,
            dropout_step=step if self.dropout else None,
        )
        return self.decoder(coefficients, activity * value[:, None, :])


def resident_objective(
    inputs: ObjectiveInputs,
    reconstruction_head: Tensor,
    similarities: Tensor,
    roots: Tensor,
    observation_bank: Tensor,
    rows: Tensor,
    hidden: Tensor,
) -> Tensor:
    """Keep the existing loss weights and its masked graph reconstruction on CUDA."""
    objective = p7_base_loss(inputs)
    reconstruction = (
        inputs.full_queries @ reconstruction_head - inputs.reconstruction_target
    ).square().mean()
    scores = similarities[roots[rows]].masked_fill(hidden[None, :], -torch.inf)
    logits, donors = scores.topk(16, dim=-1)
    valid = hidden[rows].all() & logits.isfinite().all() & ~hidden[donors].any()
    torch.ops.aten._assert_async.msg(valid, "Ineligible FIT donor in masked reconstruction")
    observations = observation_bank.detach().float()
    estimated = ((logits / 0.18).softmax(-1)[..., None] * observations[donors]).sum(1)
    proxy = (estimated - observations[rows]).square().mean() / observations.square().mean().clamp_min(1e-12)
    return objective + 0.1 * reconstruction + 0.1 * proxy


def p7_base_loss(batch: ObjectiveInputs) -> Tensor:
    """Preserve the generated P7 objective's zero VarPro term and sum order."""
    coefficients = batch.coefficients
    residual = coefficients @ batch.response_basis.T - batch.matched_response
    coefficient = 0.1 * (
        batch.reliability * residual.square().mean(1) * batch.gene_mse_scale
    ).mean()
    placeholder = coefficients.sum() * 0.0
    matrix = batch.retrieval_matrix
    eye = torch.eye(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
    metric = 0.1 * (matrix.T @ matrix - eye).square().sum() / matrix.shape[0]
    alignment = (
        batch.reliability * (1 - F.cosine_similarity(batch.query, batch.teacher_keys.detach(), dim=1))
    ).mean()
    reconstruction = batch.full_queries.sum() * 0.0
    total = sum((coefficient, placeholder, metric, alignment, reconstruction))
    gene = 0.2 * (
        batch.reliability * (1 - mil_row_correlation(batch.gene_prediction, batch.gene_target))
    ).mean()
    return total - placeholder + gene


def recover_response(
    base: Tensor, weights: Tensor, residuals: Tensor, reliability: Tensor | None,
) -> Tensor:
    """Adjust only the off-basis residual weights at evaluation, as in the P8 replay."""
    if reliability is not None:
        weights = reliability_weights(weights, reliability)
    return base + 0.75 * (weights @ residuals)
