"""Recompute the predictor objective from tensor-level model outputs and targets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields

import torch
from viper.config import MetricConfig
from viper.metrics import MetricContext, metric

from rico.loss.mil.objective import ObjectiveInputs, compute_objective


@metric(metric_id="shared_program_objective", mode="stateless")
def mil_objective(
    context: MetricContext[MetricConfig],
    batch: ObjectiveInputs | Mapping[str, torch.Tensor],
) -> float:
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
        total = compute_objective(batch.detached()).total
    if not bool(torch.isfinite(total)):
        raise ValueError("Nonfinite predictor objective")
    return float(total.detach().cpu())
