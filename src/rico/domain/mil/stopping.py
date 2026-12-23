"""Predeclared training budget and TUNE-only branch termination."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from .settings import PredictorUpdates, TuneThresholds


class StoppingPolicy(Protocol):
    @property
    def minimum_passes(self) -> int: ...
    @property
    def plateau_patience(self) -> int: ...
    @property
    def negative_margin(self) -> float: ...
    @property
    def reference_curve(self) -> tuple[float, ...]: ...


def learning_rate_multiplier(
    epoch: int, maximum: int, settings: PredictorUpdates = PredictorUpdates()
) -> float:
    start = settings.constant_passes
    if maximum <= start or epoch <= start:
        return 1.0
    position = min(1.0, (epoch - start) / (maximum - start))
    floor = settings.final_rate_fraction
    return floor + (1.0 - floor) * 0.5 * (1 + math.cos(math.pi * position))


def stop_reason(
    curve: Sequence[float],
    recipe: StoppingPolicy,
    thresholds: TuneThresholds = TuneThresholds(),
) -> str | None:
    n = len(curve)
    if n < recipe.minimum_passes:
        return None
    window = thresholds.reference_window
    ref = recipe.reference_curve
    if len(ref) >= n and n >= window:
        behind = all(
            curve[j] < ref[j] - recipe.negative_margin for j in range(n - window, n)
        )
        stalled = (
            max(curve[-window:])
            <= max(curve[:-window], default=-math.inf)
            + thresholds.reference_improvement
        )
        if behind and stalled:
            return "negative_branch: matched passes below reference by margin, stalled"
    patience = recipe.plateau_patience
    if (
        n > patience
        and max(curve[-patience:])
        <= max(curve[:-patience]) + thresholds.plateau_improvement
    ):
        return "tune_plateau"
    return None
