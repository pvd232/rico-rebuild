"""Expose training losses as registered VIPER metrics and measurements."""

from __future__ import annotations

from viper.config import MetricConfig
from viper.metrics import (
    MetricContext,
    measure,
    metric,
)

from rico.loss.functions import (
    cosine_similarity_loss,
    hopfield_dual_kl_loss,
    mse_response_loss,
    pearson_delta_loss,
)


@metric(metric_id="monitor_tune_correlation", mode="stateless")
def monitor_tune_correlation(
    _context: MetricContext[MetricConfig], value: float
) -> float:
    """Measure tune split correlation during training."""
    return float(value)


TUNE_CORRELATION_MEASURE = measure(monitor_tune_correlation)

__all__ = [
    "TUNE_CORRELATION_MEASURE",
    "cosine_similarity_loss",
    "hopfield_dual_kl_loss",
    "monitor_tune_correlation",
    "mse_response_loss",
    "pearson_delta_loss",
]
