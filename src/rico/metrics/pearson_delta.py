"""Measure how well predicted expression changes reproduce each perturbation's response."""

from __future__ import annotations

import numpy as np
from viper.artifact_values import Readable
from viper.metrics import metric

from rico.metrics.pearson import pearson_delta_torch


@metric(metric_id="tune_pearson_delta")
def pearson_delta(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Return the mean correlation between predicted and measured expression changes.

    Each row represents one perturbation. Each column represents one gene.
    The caller must supply both matrices in the same perturbation and gene
    order.

    For each perturbation, center each profile across genes and compute its
    Pearson correlation on the CPU in float64. The denominator has a floor
    of 1e-8, so a constant profile contributes zero. Each finite correlation
    has equal weight. Return NaN if every correlation is nonfinite.
    """
    return pearson_delta_torch(
        predictions,
        targets,
        device="cpu",
    )


@metric(metric_id="pearson_delta")
def saved_pearson_delta(predictions: Readable) -> float:
    """Rescore the two matrices saved by an evaluation stage.

    VIPER binds the predictions output by name when checking a benchmark.
    Both models save the prediction and measured change in the same archive.
    Reject incomplete profiles before computing the mean correlation.
    """
    with predictions.open() as stream, np.load(stream, allow_pickle=False) as data:
        predicted, measured = data["prediction"], data["target"]
    if (
        not predicted.size
        or not np.isfinite(predicted).all()
        or not np.isfinite(measured).all()
    ):
        raise ValueError("Benchmark profiles must be nonempty and finite")
    return pearson_delta_torch(predicted, measured, device="cpu")
