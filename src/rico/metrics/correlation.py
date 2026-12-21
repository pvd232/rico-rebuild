"""Row correlation statistics in the models' native training dtype."""

from __future__ import annotations

import numpy as np
from torch import Tensor


def row_correlation(left: Tensor, right: Tensor) -> Tensor:
    """Return Pearson correlation per row; constant rows contribute zero.

    The denominator floor preserves the historical float32 selection statistic.
    Inputs must have identical, nonempty row and feature axes.
    """
    if left.ndim != 2 or left.shape != right.shape or min(left.shape) == 0:
        raise ValueError("Correlation requires aligned nonempty matrices")
    a = left - left.mean(1, keepdim=True)
    b = right - right.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-8)


def mil_row_correlation(left: Tensor, right: Tensor) -> Tensor:
    """MIL correlation with additive epsilon, preserving its training reductions."""
    if left.ndim != 2 or left.shape != right.shape or min(left.shape) == 0:
        raise ValueError("Correlation requires aligned nonempty matrices")
    a = left - left.mean(1, keepdim=True)
    b = right - right.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-8)


def family_row_correlation_mean(left: np.ndarray, right: np.ndarray) -> float:
    """Return mean Pearson correlation across paired finite matrix rows."""
    if left.shape != right.shape:
        raise ValueError("predicted and observed tune coefficients differ in shape")
    left_centered = left - left.mean(axis=1, keepdims=True)
    right_centered = right - right.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(left_centered, axis=1) * np.linalg.norm(
        right_centered, axis=1
    )
    correlations = np.divide(
        np.sum(left_centered * right_centered, axis=1),
        denominator,
        out=np.zeros(left.shape[0], dtype=np.float32),
        where=denominator > 0.0,
    )
    return float(np.mean(correlations))


def response_row_correlation_mean(left: np.ndarray, right: np.ndarray) -> float:
    """Return the mean rowwise Pearson correlation for two response matrices."""
    x = np.array(left, dtype=np.float64, copy=True)
    y = np.array(right, dtype=np.float64, copy=True)
    if x.shape != y.shape:
        raise ValueError(f"row-correlation shapes differ: {x.shape} != {y.shape}")
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    denominator = np.maximum(
        np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1),
        1.0e-12,
    )
    return float(np.mean(np.sum(x * y, axis=1) / denominator))
