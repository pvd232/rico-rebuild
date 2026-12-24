"""Paired, perturbation-level diagnostics for frozen graph interventions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.stats import spearmanr


def unit_rows(values: np.ndarray) -> np.ndarray:
    """Center responses in float64 and normalize each perturbation independently."""
    a = np.asarray(values, dtype=np.float64)
    a = a - a.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(a).all() or np.any(norm <= 0):
        raise ValueError("Nonfinite or constant response")
    return a / norm


def pearson(values: np.ndarray, truth: np.ndarray) -> np.ndarray:
    if values.shape != truth.shape:
        raise ValueError("Response axes differ")
    return (unit_rows(values) * unit_rows(truth)).sum(axis=-1)


def distribution(value: np.ndarray) -> dict[str, Any]:
    """Conditional paired perturbation uncertainty, averaging fitted seeds first."""
    y = value.mean(0) if value.ndim == 2 else value
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Expected finite per-query effect")
    index = np.random.default_rng(123465).integers(0, len(y), (20000, len(y)))
    return dict(
        mean=float(y.mean()),
        median=float(np.median(y)),
        interval=np.quantile(y[index].mean(1), [0.025, 0.975]).tolist(),
        per_seed=value.mean(1).tolist() if value.ndim == 2 else None,
        positive=int((y > 0).sum()),
        positive_every_seed=int((value > 0).all(0).sum()) if value.ndim == 2 else None,
        n=len(y),
    )


@dataclass(frozen=True)
class GraphDiagnostics:
    """Same-checkpoint graph effects, with rows=fits and columns=queries."""

    names: np.ndarray
    graph_on: np.ndarray
    graph_zero: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.graph_on.ndim != 2
            or self.graph_on.shape != self.graph_zero.shape
            or self.graph_on.shape[1] != len(self.names)
            or len(np.unique(self.names)) != len(self.names)
            or not np.isfinite(self.graph_on).all()
            or not np.isfinite(self.graph_zero).all()
        ):
            raise ValueError("Invalid paired diagnostic axes")

    @property
    def effect(self) -> np.ndarray:
        return self.graph_on - self.graph_zero

    @property
    def cohorts(self) -> dict[str, np.ndarray]:
        helped = (self.effect > 0).all(0)
        harmed = (self.effect < 0).all(0)
        return dict(
            all=np.ones(len(self.names), bool),
            helped=helped,
            harmed=harmed,
            mixed=~(helped | harmed),
            harmed_without_trex2=harmed & (self.names != "TREX2"),
            helped_without_tango6=helped & (self.names != "TANGO6"),
        )

    def effects_by_cohort(self, effects: np.ndarray) -> dict[str, Any]:
        if effects.shape != self.effect.shape:
            raise ValueError("Effect does not match paired axes")
        return {
            k: distribution(effects[:, mask])
            for k, mask in self.cohorts.items()
            if mask.any()
        }

    def feature_by_cohort(self, value: np.ndarray) -> dict[str, Any]:
        if value.ndim == 2:
            if value.shape != self.effect.shape:
                raise ValueError("Feature does not match paired axes")
            value = value.mean(0)
        if value.shape != self.names.shape or not np.isfinite(value).all():
            raise ValueError("Feature does not match query axes")
        return dict(
            means={
                k: float(value[m].mean()) for k, m in self.cohorts.items() if m.any()
            },
            spearman=float(spearmanr(value, self.effect.mean(0)).statistic)
            if np.ptp(value) > 0
            else None,
        )

    def summarize(
        self, features: Mapping[str, np.ndarray], omissions: Mapping[str, np.ndarray]
    ) -> dict[str, Any]:
        cohort = self.cohorts
        return dict(
            effect=self.effects_by_cohort(self.effect),
            graph_on=self.effects_by_cohort(self.graph_on),
            graph_zero=self.effects_by_cohort(self.graph_zero),
            across_seed_correlation=np.corrcoef(self.effect).tolist(),
            features={name: self.feature_by_cohort(v) for name, v in features.items()},
            omitted_minus_full={
                name: self.effects_by_cohort(v) for name, v in omissions.items()
            },
            rows=[
                dict(
                    gene=str(name),
                    cohort=next(
                        k for k in ("helped", "harmed", "mixed") if cohort[k][i]
                    ),
                    graph_on=self.graph_on[:, i].tolist(),
                    graph_zero=self.graph_zero[:, i].tolist(),
                    effect=self.effect[:, i].tolist(),
                    features={
                        k: np.asarray(v)[..., i].tolist() for k, v in features.items()
                    },
                    omitted_minus_full={
                        k: v[:, i].tolist() for k, v in omissions.items()
                    },
                )
                for i, name in enumerate(self.names)
            ],
        )


def crossfit_omission(
    features: np.ndarray, gain: np.ndarray, *, clip: float | None = None
) -> dict[str, Any]:
    """Leave each query out across all seeds; one fixed ridge, no HOLD use."""
    y = gain.mean(0)
    if features.shape[0] != len(y) or features.ndim != 2:
        raise ValueError("Crossfit query axis differs")
    fitted = np.clip(y, -clip, clip) if clip is not None else y
    predicted = np.empty_like(y)
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        x = (features - features[train].mean(0)) / features[train].std(0).clip(min=1e-7)
        a = x[train]
        b = np.linalg.solve(
            a.T @ a + len(a) * np.eye(a.shape[1]),
            a.T @ (fitted[train] - fitted[train].mean()),
        )
        predicted[i] = fitted[train].mean() + x[i] @ b
    choose = predicted > 0
    observed = gain * choose[None, :]
    return dict(
        selected=int(choose.sum()),
        selected_beneficial=int((choose & (y > 0)).sum()),
        gains=distribution(observed),
        prediction=predicted.tolist(),
        chosen=choose.tolist(),
        training_effect_clip=clip,
    )
