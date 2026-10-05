"""Mean squared reconstruction error computed from declared prediction arrays."""

from __future__ import annotations

import numpy as np
from viper.config import MetricConfig
from viper.metrics import MetricContext, metric


@metric(metric_id="reconstruction_mse", mode="stateless")
def reconstruction_mse(context: MetricContext[MetricConfig]) -> float:
    with np.load(context.artifacts["predictions"], allow_pickle=False) as data:
        prediction, target = data["prediction"], data["target"]
        if (
            prediction.shape != target.shape
            or not np.isfinite(prediction).all()
            or not np.isfinite(target).all()
        ):
            raise ValueError("Reconstruction axes or values differ")
        return float(
            np.square(prediction.astype(np.float64) - target.astype(np.float64)).mean()
        )
