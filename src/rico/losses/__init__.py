"""Modular loss functions and VIPER metric registrations for RICO."""

from __future__ import annotations

from rico.losses.functions import (
    cosine_similarity_loss,
    hopfield_dual_kl_loss,
    mse_response_loss,
    pearson_delta_loss,
)
from rico.losses.metrics import (
    PEARSON_DELTA_BENCHMARK,
    TUNE_CORRELATION_MEASURE,
    eval_pearson_delta,
    monitor_tune_correlation,
)

__all__ = [
    "PEARSON_DELTA_BENCHMARK",
    "TUNE_CORRELATION_MEASURE",
    "cosine_similarity_loss",
    "eval_pearson_delta",
    "hopfield_dual_kl_loss",
    "monitor_tune_correlation",
    "mse_response_loss",
    "pearson_delta_loss",
]
