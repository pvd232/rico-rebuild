"""Modular loss functions and training metric registrations for RICO."""

from __future__ import annotations

from rico.losses.functions import (
    cosine_similarity_loss,
    hopfield_dual_kl_loss,
    mse_response_loss,
    pearson_delta_loss,
)
from rico.losses.metrics import (
    TUNE_CORRELATION_MEASURE,
    monitor_tune_correlation,
)

__all__ = [
    "TUNE_CORRELATION_MEASURE",
    "cosine_similarity_loss",
    "hopfield_dual_kl_loss",
    "monitor_tune_correlation",
    "mse_response_loss",
    "pearson_delta_loss",
]
