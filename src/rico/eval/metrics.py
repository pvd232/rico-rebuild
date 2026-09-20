"""Evaluation metrics for cellular perturbation readouts."""

from __future__ import annotations

import numpy as np


def pearson_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute row-wise Pearson correlation between two 2D matrices."""
    A = np.asarray(a, dtype=np.float64, order="C")
    B = np.asarray(b, dtype=np.float64, order="C")
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError(
            f"expected identical 2D shape, got A={list(A.shape)} B={list(B.shape)}"
        )

    A0 = A - A.mean(axis=1, keepdims=True)
    B0 = B - B.mean(axis=1, keepdims=True)
    den = np.linalg.norm(A0, axis=1) * np.linalg.norm(B0, axis=1) + 1e-8
    return (np.sum(A0 * B0, axis=1) / den).astype(np.float64, copy=False)


def pearson_delta(pred_deltas: np.ndarray, true_deltas: np.ndarray) -> float:
    """Calculate mean holdout Pearson Delta across all valid condition rows."""
    rows = pearson_rows(pred_deltas, true_deltas)
    rows = np.asarray(rows, dtype=np.float64)
    rows = rows[np.isfinite(rows)]
    return float(np.mean(rows)) if int(rows.size) else float("nan")
