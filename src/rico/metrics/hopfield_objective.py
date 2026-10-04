"""Registered Hopfield objective and its historical float32 selection statistic."""

import torch
from viper.config import MetricConfig
from viper.metrics import MetricContext, metric
from rico.domain.hopfield.asymmetric.objectives import (
    loss_terms,
    weighted_loss,
    row_correlation,
)


@metric(metric_id="hopfield_objective", mode="stateless")
def hopfield_objective(
    context: MetricContext[MetricConfig], similarity, reference, data, policy, weights
):
    with torch.no_grad():
        terms, _, _ = loss_terms(similarity, reference, data, "fit", policy)
        return float(weighted_loss(terms, weights))


@metric(metric_id="hopfield_selection_pearson", mode="stateless")
def hopfield_selection_pearson(
    context: MetricContext[MetricConfig], predictions, targets
):
    return float(row_correlation(predictions, targets).mean())
