"""Registered FIT objective and the float32 TUNE selection statistic."""

from __future__ import annotations

import torch
from torch import Tensor
from viper.config import MetricConfig
from viper.metrics import MetricContext, metric

from rico.loss.hopfield.objective import (
    LossWeights,
    loss_terms,
    weighted_loss,
)
from rico.metrics.correlation import row_correlation


@metric(metric_id="hopfield_objective", mode="stateless")
def hopfield_objective(
    context: MetricContext[MetricConfig],
    similarity: Tensor,
    reference: Tensor,
    values: Tensor,
    target: Tensor,
    temperature: float,
    weights: LossWeights,
) -> float:
    """Measure the same scalar used for the FIT optimizer update."""
    with torch.no_grad():
        terms = loss_terms(similarity, reference, values, target, temperature)
        return float(weighted_loss(terms, weights))


@metric(metric_id="hopfield_selection_pearson", mode="stateless")
def hopfield_selection_pearson(
    context: MetricContext[MetricConfig], predictions: Tensor, targets: Tensor
) -> float:
    """Average per-perturbation Pearson correlation for checkpoint selection."""
    return float(row_correlation(predictions, targets).mean())
