"""Five terms train the MIL predictor to reproduce FIT perturbation responses.

Correlation in the training loss uses the model dtype. Checkpoint selection
scores TUNE separately in float64.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch.nn import functional as F

from rico.domain.mil.settings import PredictorLoss
from rico.loss.mil.reconstruction import fixed_target_varpro
from rico.metrics.correlation import mil_row_correlation


@dataclass(frozen=True)
class ObjectiveInputs:
    coefficients: torch.Tensor
    response_basis: torch.Tensor
    matched_response: torch.Tensor
    gene_prediction: torch.Tensor
    gene_target: torch.Tensor
    reliability: torch.Tensor
    gene_mse_scale: torch.Tensor
    query: torch.Tensor
    teacher_keys: torch.Tensor
    retrieval_matrix: torch.Tensor
    full_queries: torch.Tensor
    reconstruction_target: torch.Tensor

    def detached(self) -> "ObjectiveInputs":
        """A graph-free view for measurement before the optimizer changes weights."""
        return type(self)(
            **{f.name: getattr(self, f.name).detach() for f in fields(self)}
        )


@dataclass(frozen=True)
class ObjectiveResult:
    total: torch.Tensor
    terms: dict[str, torch.Tensor]


def compute_objective(
    batch: ObjectiveInputs,
    settings: PredictorLoss = PredictorLoss(),
    *,
    direct_head: torch.Tensor | None = None,
    proxy_penalty: torch.Tensor | None = None,
) -> ObjectiveResult:
    """Weight each loss and return its contribution alongside the total.

    Batch-local terms use reliability-weighted means (not normalization by the
    sum of reliability). The matrix penalty and FIT-wide VarPro reconstruction
    are included once per optimizer batch. VarPro fits its ridge solution with
    stopped gradients so that only the query features receive updates.
    """
    if batch.coefficients.ndim != 2 or batch.response_basis.ndim != 2:
        raise ValueError("Coefficients and response basis must be matrices")
    n, width = batch.coefficients.shape
    genes = batch.response_basis.shape[0]
    if n == 0 or batch.response_basis.shape[1] != width:
        raise ValueError("Invalid coefficient/basis axes")
    if any(
        x.shape != (n, genes)
        for x in (batch.matched_response, batch.gene_prediction, batch.gene_target)
    ):
        raise ValueError("Gene response axes differ")
    if batch.reliability.shape != (n,) or batch.gene_mse_scale.ndim != 0:
        raise ValueError("Expected one reliability per query and a scalar MSE scale")
    if (
        batch.query.ndim != 2
        or batch.query.shape[0] != n
        or batch.teacher_keys.shape != batch.query.shape
    ):
        raise ValueError("Query and teacher-key axes differ")
    if (
        batch.retrieval_matrix.ndim != 2
        or batch.retrieval_matrix.shape[0] == 0
        or batch.retrieval_matrix.shape[0] != batch.retrieval_matrix.shape[1]
    ):
        raise ValueError("Retrieval transformation must be a nonempty square matrix")
    if (
        batch.full_queries.ndim != 2
        or batch.full_queries.shape[0] == 0
        or batch.full_queries.shape[1] != batch.query.shape[1]
        or batch.reconstruction_target.shape != (batch.full_queries.shape[0], genes)
    ):
        raise ValueError("FIT reconstruction axes differ")
    error = (
        (batch.coefficients @ batch.response_basis.T - batch.matched_response)
        .square()
        .mean(1)
    )
    # Keep the accepted summation order, including the zero placeholder, so the
    # extraction does not reassociate floating-point additions or gradients.
    parts = dict(
        coefficient=settings.coefficient
        * (batch.reliability * error * batch.gene_mse_scale).mean(),
        gene_correlation=batch.coefficients.sum() * 0.0,
    )
    matrix = batch.retrieval_matrix
    eye = torch.eye(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
    parts["metric_regularization"] = (
        settings.metric_regularization
        * (matrix.T @ matrix - eye).square().sum()
        / matrix.shape[0]
    )
    parts["alignment"] = (
        settings.alignment
        * (
            batch.reliability
            * (1 - F.cosine_similarity(batch.query, batch.teacher_keys.detach(), dim=1))
        ).mean()
    )
    parts["reconstruction"] = (
        batch.full_queries.sum() * 0.0
        if direct_head is not None
        else settings.reconstruction
        * fixed_target_varpro(
            batch.full_queries,
            batch.reconstruction_target,
            ridge=settings.reconstruction_ridge,
        )
    )
    total = sum(parts.values())
    loss = (
        settings.gene_correlation
        * (
            batch.reliability
            * (1 - mil_row_correlation(batch.gene_prediction, batch.gene_target))
        ).mean()
    )
    total = total - parts["gene_correlation"] + loss
    parts["gene_correlation"] = loss
    total = learned_objective_terms(batch, total, parts, direct_head, proxy_penalty)
    return ObjectiveResult(total, parts)


def learned_objective_terms(
    batch: ObjectiveInputs,
    total: torch.Tensor,
    parts: dict[str, torch.Tensor],
    direct_head: torch.Tensor | None,
    proxy_penalty: torch.Tensor | None,
) -> torch.Tensor:
    if direct_head is not None:
        if proxy_penalty is None:
            raise ValueError("G requires masked proxy reconstruction")
        aux = (
            0.1
            * (batch.full_queries @ direct_head - batch.reconstruction_target)
            .square()
            .mean()
        )
        total = total + aux + 0.1 * proxy_penalty
        parts["reconstruction"] = aux
        parts["masked_proxy"] = proxy_penalty
    elif proxy_penalty is not None:
        raise ValueError("Proxy loss is specific to learned G identity")
    return total
