"""Row correlation statistics in the models' native training dtype."""

from __future__ import annotations

from torch import Tensor


def row_correlation(left: Tensor, right: Tensor) -> Tensor:
    """Return Pearson correlation per row; constant rows contribute zero.

    The denominator floor preserves the float32 statistic used for selection.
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
