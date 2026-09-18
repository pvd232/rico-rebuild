"""Compute the canonical MANTRA row-wise PearsonDelta metric."""

import numpy as np


def pearson_delta_rows(
    predicted_deltas: np.ndarray, true_deltas: np.ndarray
) -> np.ndarray:
    """Return one Pearson correlation for each paired perturbation row."""

    prediction = np.asarray(predicted_deltas, dtype=np.float64, order="C")
    truth = np.asarray(true_deltas, dtype=np.float64, order="C")
    if prediction.shape != truth.shape or prediction.ndim != 2:
        raise ValueError("PearsonDelta arrays must be paired two-dimensional matrices")
    prediction = prediction - prediction.mean(axis=1, keepdims=True)
    truth = truth - truth.mean(axis=1, keepdims=True)
    denominator = (
        np.linalg.norm(prediction, axis=1) * np.linalg.norm(truth, axis=1) + 1.0e-8
    )
    return (np.sum(prediction * truth, axis=1) / denominator).astype(
        np.float64, copy=False
    )


def pearson_delta(predicted_deltas: np.ndarray, true_deltas: np.ndarray) -> float:
    """Average finite row-wise correlations on one named response surface."""

    rows = pearson_delta_rows(predicted_deltas, true_deltas)
    finite = rows[np.isfinite(rows)]
    return float(np.mean(finite)) if finite.size else float("nan")
