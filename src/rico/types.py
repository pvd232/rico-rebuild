"""Shared statistical split/refit policy types."""

from __future__ import annotations

from typing import Literal, TypeAlias

CellLine: TypeAlias = Literal["k562", "rpe1"]

RefitScope: TypeAlias = Literal["fit_only", "fit_and_tune"]

FIT_SPLITS: tuple[Literal["fit"], ...] = ("fit",)
FIT_TUNE_SPLITS: tuple[Literal["fit", "tune"], ...] = ("fit", "tune")


def refit_splits(scope: RefitScope) -> tuple[str, ...]:
    """Resolve the response-bearing splits allowed to fit a transformation."""
    if scope == "fit_only":
        return FIT_SPLITS
    if scope == "fit_and_tune":
        return FIT_TUNE_SPLITS
    raise ValueError(f"unsupported refit scope: {scope!r}")
