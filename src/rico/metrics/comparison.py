"""Paired perturbation comparisons for saved prediction matrices."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np

from rico.metrics.pearson import pearson_rows


class PairedComparison(TypedDict):
    delta: float
    ci95: list[float]
    n: int
    resamples: int
    bootstrap_seed: int
    positive: bool
    per_identity: dict[str, float]


def paired(reference: str | Path, candidate: str | Path) -> PairedComparison:
    """Paired perturbation bootstrap; exact identities and target arrays required."""
    with (
        np.load(reference, allow_pickle=False) as r,
        np.load(candidate, allow_pickle=False) as c,
    ):
        for key in ("perts", "genes", "target"):
            np.testing.assert_array_equal(r[key], c[key])
        delta = (
            pearson_rows(c["prediction"], c["target"])
            - pearson_rows(r["prediction"], r["target"])
        ).numpy()
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite paired observations")
        rng = np.random.default_rng(20261003)
        boot = np.concatenate(
            [
                delta[rng.integers(len(delta), size=(200, len(delta)))].mean(1)
                for _ in range(50)
            ]
        )
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return PairedComparison(
            delta=float(delta.mean()),
            ci95=[float(lo), float(hi)],
            n=len(delta),
            resamples=10000,
            bootstrap_seed=20261003,
            positive=bool(delta.mean() >= 0.0005 and lo > 0),
            per_identity=dict(zip(map(str, r["perts"]), map(float, delta))),
        )
