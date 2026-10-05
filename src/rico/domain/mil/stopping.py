"""Predeclared training budget and TUNE-only branch termination."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol


class StoppingPolicy(Protocol):
    @property
    def minimum_passes(self) -> int: ...
    @property
    def plateau_patience(self) -> int: ...
    @property
    def negative_margin(self) -> float: ...
    @property
    def reference_curve(self) -> tuple[float, ...]: ...


def learning_rate_multiplier(epoch: int, maximum: int) -> float:
    if maximum <= 8 or epoch <= 8:
        return 1.0
    position = min(1.0, (epoch - 8) / (maximum - 8))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * position))


def stop_reason(curve: Sequence[float], recipe: StoppingPolicy) -> str | None:
    n = len(curve)
    if n < recipe.minimum_passes:
        return None
    # Both arms must have measurements at the same four training budgets.
    ref = recipe.reference_curve
    if len(ref) >= n and n >= 4:
        behind = all(
            curve[j] < ref[j] - recipe.negative_margin for j in range(n - 4, n)
        )
        stalled = max(curve[-4:]) <= max(curve[:-4], default=-math.inf) + 0.0002
        if behind and stalled:
            return "negative_branch: four matched passes below reference by margin, stalled"
    patience = recipe.plateau_patience
    if n > patience and max(curve[-patience:]) <= max(curve[:-patience]) + 0.0001:
        return "tune_plateau"
    return None
