"""Expose stateless losses as registered VIPER metrics and measurements."""

from __future__ import annotations

import json
from typing import Any
import numpy as np
import torch
from viper.config import MetricConfig
from viper.metrics import FloatComparator, MetricContext, MetricDependency, measure, metric

from rico.eval.metrics import pearson_delta
from rico.losses.functions import (
    cosine_similarity_loss,
    hopfield_dual_kl_loss,
    mse_response_loss,
    pearson_delta_loss,
)


@metric(metric_id="eval_pearson_delta", mode="stateless")
def eval_pearson_delta(context: MetricContext[MetricConfig]) -> float:
    """Measure holdout Pearson Delta against benchmark truth."""
    report = json.loads(
        context.artifacts["evaluation_report"].read_text(encoding="utf-8")
    )
    candidate = report.get("candidate", {})
    return float(candidate.get("pearson_delta", 0.0))


@metric(metric_id="monitor_tune_correlation", mode="stateless")
def monitor_tune_correlation(_context: MetricContext[MetricConfig], value: float) -> float:
    """Measure tune split correlation during training."""
    return float(value)


PEARSON_DELTA_BENCHMARK = measure(
    eval_pearson_delta,
    dependencies=(
        MetricDependency(
            source="artifact",
            name="evaluation_report",
            data_role="benchmark",
        ),
    ),
    comparator=FloatComparator(mode="exact"),
)

TUNE_CORRELATION_MEASURE = measure(monitor_tune_correlation)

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
