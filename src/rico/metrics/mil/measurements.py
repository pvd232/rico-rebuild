"""Recompute the loss used to train the multiple-instance learning predictor."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields

import torch
from viper.config import MetricConfig
from viper.metrics import metric

from rico.domain.mil.settings import PredictorLoss
from rico.loss.mil.objective import (
    ObjectiveInputs,
    compute_objective,
)


class MILObjectiveConfig(MetricConfig):
    """Keep the predictor loss settings with the frozen VIPER measurement."""

    loss: PredictorLoss = PredictorLoss()


@metric(metric_id="shared_program_objective")
def mil_objective(
    *,
    coefficients: torch.Tensor,
    response_basis: torch.Tensor,
    matched_response: torch.Tensor,
    gene_prediction: torch.Tensor,
    gene_target: torch.Tensor,
    reliability: torch.Tensor,
    gene_mse_scale: torch.Tensor,
    query: torch.Tensor,
    teacher_keys: torch.Tensor,
    retrieval_matrix: torch.Tensor,
    full_queries: torch.Tensor,
    reconstruction_target: torch.Tensor,
    config: MILObjectiveConfig = MILObjectiveConfig(),
) -> float:
    """Recompute the MIL loss from the tensors used for one optimizer update.

    VIPER binds named tensors directly. During training, the stage logs the
    detached total once per batch. Passing the original tensors here also
    allows an independent calculation without a second optimizer update.
    """
    return recompute_mil_objective(
        ObjectiveInputs(
            coefficients=coefficients,
            response_basis=response_basis,
            matched_response=matched_response,
            gene_prediction=gene_prediction,
            gene_target=gene_target,
            reliability=reliability,
            gene_mse_scale=gene_mse_scale,
            query=query,
            teacher_keys=teacher_keys,
            retrieval_matrix=retrieval_matrix,
            full_queries=full_queries,
            reconstruction_target=reconstruction_target,
        ),
        config.loss,
    )


@metric(metric_id="learned_g_objective")
def learned_g_objective(
    *,
    coefficients: torch.Tensor,
    response_basis: torch.Tensor,
    matched_response: torch.Tensor,
    gene_prediction: torch.Tensor,
    gene_target: torch.Tensor,
    reliability: torch.Tensor,
    gene_mse_scale: torch.Tensor,
    query: torch.Tensor,
    teacher_keys: torch.Tensor,
    retrieval_matrix: torch.Tensor,
    full_queries: torch.Tensor,
    reconstruction_target: torch.Tensor,
    direct_head: torch.Tensor,
    proxy_penalty: torch.Tensor,
    config: MILObjectiveConfig = MILObjectiveConfig(),
) -> float:
    """G's direct reconstruction and masked proxy loss augment the native objective."""
    batch = ObjectiveInputs(
        coefficients,
        response_basis,
        matched_response,
        gene_prediction,
        gene_target,
        reliability,
        gene_mse_scale,
        query,
        teacher_keys,
        retrieval_matrix,
        full_queries,
        reconstruction_target,
    )
    with torch.no_grad():
        value = compute_objective(
            batch.detached(),
            config.loss,
            direct_head=direct_head.detach(),
            proxy_penalty=proxy_penalty.detach(),
        ).total
    if not bool(torch.isfinite(value)):
        raise ValueError("Nonfinite learned G objective")
    return float(value.cpu())


@metric(metric_id="direct_student_objective")
def direct_student_objective(
    *,
    coefficients: torch.Tensor,
    response_basis: torch.Tensor,
    matched_response: torch.Tensor,
    gene_prediction: torch.Tensor,
    gene_target: torch.Tensor,
    reliability: torch.Tensor,
    gene_mse_scale: torch.Tensor,
    query: torch.Tensor,
    full_queries: torch.Tensor,
    reconstruction_target: torch.Tensor,
    direct_head: torch.Tensor,
    proxy_penalty: torch.Tensor,
    config: MILObjectiveConfig,
) -> float:
    """Give the donor-free objective its own definition in the VIPER registry."""
    if (
        config.loss.alignment
        or config.loss.metric_regularization
        or config.loss.region_alignment
    ):
        raise ValueError("Unexpected donor loss for a direct student")
    return learned_g_objective(
        coefficients=coefficients,
        response_basis=response_basis,
        matched_response=matched_response,
        gene_prediction=gene_prediction,
        gene_target=gene_target,
        reliability=reliability,
        gene_mse_scale=gene_mse_scale,
        query=query,
        teacher_keys=torch.zeros_like(query),
        retrieval_matrix=query.new_ones((1, 1)),
        full_queries=full_queries,
        reconstruction_target=reconstruction_target,
        direct_head=direct_head,
        proxy_penalty=proxy_penalty,
        config=config,
    )


def recompute_mil_objective(
    batch: ObjectiveInputs | Mapping[str, torch.Tensor],
    settings: PredictorLoss = PredictorLoss(),
) -> float:
    """Return the MIL predictor's training loss from the tensors for one update.

    The loss measures how well the predictor reconstructs expression changes
    and how closely each perturbation's query matches the representation
    the teacher learned from its cells. It also penalizes distortion by the
    retrieval matrix and measures reconstruction across the full FIT set.

    Supply an ObjectiveInputs instance or a mapping with one tensor for
    each field. Detaching the tensors keeps the measurement outside the
    optimizer's gradient calculation.
    """
    if isinstance(batch, Mapping):
        expected = {field.name for field in fields(ObjectiveInputs)}

        if set(batch) != expected or not all(
            torch.is_tensor(value) for value in batch.values()
        ):
            raise TypeError("Expected the complete tensor-level objective inputs")

        batch = ObjectiveInputs(**batch)

    if not isinstance(batch, ObjectiveInputs):
        raise TypeError(
            "Expected tensor-level ObjectiveInputs, not precomputed loss terms"
        )

    with torch.no_grad():
        total = compute_objective(batch.detached(), settings).total

    if not bool(torch.isfinite(total)):
        raise ValueError("Nonfinite predictor objective")

    return float(total.detach().cpu())
