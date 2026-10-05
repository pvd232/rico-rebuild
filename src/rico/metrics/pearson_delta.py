"""One Pearson-delta metric identity, independent of data split."""

import numpy as np
from viper.config import MetricConfig
from viper.metrics import MetricContext, metric

from rico.eval.metrics import pearson_delta_torch


@metric(metric_id="pearson_delta", mode="stateless")
def pearson_delta(
    context: MetricContext[MetricConfig],
    predictions: np.ndarray | None = None,
    targets: np.ndarray | None = None,
) -> float:
    if predictions is None and targets is None:
        with np.load(context.artifacts["predictions"], allow_pickle=False) as arrays:
            return pearson_delta_torch(
                arrays["prediction"], arrays["target"], device="cpu"
            )
    if predictions is None or targets is None:
        raise ValueError("Both predictions and targets are required")
    return pearson_delta_torch(predictions, targets, device="cpu")
