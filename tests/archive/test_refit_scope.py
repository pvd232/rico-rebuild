"""Verify split-scoped refitting across response representations."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from rico.config import ResponseTargetBundleConfig
from rico.domain.cluster64 import _fit_coefficient_svd_tail
from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig, _cluster_targets
from rico.domain.hopfield.loading import _standardize
from rico.domain.response_targets import _predict_hold_shift
from rico.priors.family64 import _direct_svd64_coefficient_targets
from rico.types import refit_splits


def test_refit_scope_resolves_declared_splits() -> None:
    assert refit_splits("fit_only") == ("fit",)
    assert refit_splits("fit_and_tune") == ("fit", "tune")


def test_shared_standardization_fit_only_ignores_tune_statistics() -> None:
    rng = np.random.default_rng(1)
    fit = rng.normal(size=(80, 6)).astype(np.float32)
    tune = rng.normal(size=(20, 6)).astype(np.float32)
    hold = rng.normal(size=(10, 6)).astype(np.float32)
    changed = tune + 10_000.0

    first = _standardize(
        {"fit": fit, "tune": tune, "hold": hold},
        refit_scope="fit_only",
    )
    second = _standardize(
        {"fit": fit, "tune": changed, "hold": hold},
        refit_scope="fit_only",
    )

    assert np.array_equal(first["fit"], second["fit"])
    assert np.array_equal(first["hold"], second["hold"])


def test_cluster64_fit_only_svd_ignores_tune_coefficients() -> None:
    rng = np.random.default_rng(2)
    fit = rng.normal(size=(96, 72)).astype(np.float32)
    tune = rng.normal(size=(24, 72)).astype(np.float32)
    targets = {
        "control_coefficients_fit": fit,
        "control_coefficients_tune": tune,
    }
    changed = {
        **targets,
        "control_coefficients_tune": tune + 1_000.0,
    }

    first = _fit_coefficient_svd_tail(targets, refit_scope="fit_only")
    second = _fit_coefficient_svd_tail(changed, refit_scope="fit_only")

    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[2], second[2])


def test_family64_fit_only_direct_svd_ignores_tune_coefficients() -> None:
    rng = np.random.default_rng(3)
    coefficients = {
        "fit": rng.normal(size=(96, 72)).astype(np.float32),
        "tune": rng.normal(size=(24, 72)).astype(np.float32),
    }
    changed = {
        **coefficients,
        "tune": coefficients["tune"] * 100.0 + 500.0,
    }

    first = _direct_svd64_coefficient_targets(
        coefficients,
        64,
        whiten=True,
        refit_scope="fit_only",
    )
    second = _direct_svd64_coefficient_targets(
        changed,
        64,
        whiten=True,
        refit_scope="fit_only",
    )

    assert np.array_equal(first["fit"], second["fit"])


def test_ctrl19_fit_only_clustering_ignores_tune_state() -> None:
    rng = np.random.default_rng(4)
    fit = rng.normal(size=(160, 20)).astype(np.float32)
    tune = rng.normal(size=(40, 20)).astype(np.float32)
    changed = tune + 1_000.0
    config = Ctrl19HoldoutConfig(
        refit_scope="fit_only",
        clusters=8,
        cluster_whitening=True,
        seed=7,
    )

    first = _cluster_targets(fit, tune, config)
    second = _cluster_targets(fit, changed, config)

    for key in (
        "whiten_mean",
        "whiten_transform",
        "kmeans_centers",
        "cluster_decoder",
        "cluster_labels_fit",
    ):
        assert np.array_equal(first[3][key], second[3][key])


def test_hold_shift_fit_only_does_not_refit_on_tune_targets() -> None:
    rng = np.random.default_rng(5)
    descriptors = SimpleNamespace(
        fit=rng.normal(size=(80, 20)).astype(np.float32),
        tune=rng.normal(size=(20, 20)).astype(np.float32),
        hold=rng.normal(size=(12, 20)).astype(np.float32),
    )
    fit_shift = rng.normal(size=(80, 30)).astype(np.float32)
    tune_shift = rng.normal(size=(20, 30)).astype(np.float32)
    changed_tune = tune_shift + 1_000.0
    config = ResponseTargetBundleConfig(
        refit_scope="fit_only",
        ridge_penalties=(1.0,),
    )

    first, first_meta = _predict_hold_shift(
        descriptors,
        fit_shift,
        tune_shift,
        config,
    )
    second, second_meta = _predict_hold_shift(
        descriptors,
        fit_shift,
        changed_tune,
        config,
    )

    assert np.array_equal(first, second)
    assert first_meta.refit_scope == "fit_only"
    assert second_meta.refit_scope == "fit_only"
