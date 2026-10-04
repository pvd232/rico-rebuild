from __future__ import annotations

import numpy as np
import torch

from rico.domain.graph_svd_impute import (
    build_imputed_descriptors,
    propagate,
)


def test_alpha_zero_is_exact_identity() -> None:
    torch.manual_seed(0)
    initial = torch.randn(8, 64)
    neighbors = torch.randint(0, 8, (8, 3))
    weights = torch.softmax(torch.randn(8, 3), dim=1)
    known = torch.zeros(8, dtype=torch.bool)
    known[:3] = True
    result = propagate(
        initial,
        known_mask=known,
        neighbors=neighbors,
        weights=weights,
        steps=4,
        alpha=0.0,
    )
    torch.testing.assert_close(result, initial)


def test_known_rows_are_clamped() -> None:
    torch.manual_seed(1)
    initial = torch.randn(7, 64)
    neighbors = torch.randint(0, 7, (7, 4))
    weights = torch.softmax(torch.randn(7, 4), dim=1)
    known = torch.tensor([True, False, True, False, False, True, False])
    result = propagate(
        initial,
        known_mask=known,
        neighbors=neighbors,
        weights=weights,
        steps=5,
        alpha=1.0,
    )
    torch.testing.assert_close(result[known], initial[known])


def test_imputer_changes_only_hold_svd_block(tmp_path) -> None:
    rng = np.random.default_rng(2)
    fit = rng.normal(size=(6, 192)).astype(np.float32)
    tune = rng.normal(size=(3, 192)).astype(np.float32)
    hold = rng.normal(size=(2, 192)).astype(np.float32)
    path = tmp_path / "frozen.npz"
    np.savez_compressed(
        path,
        feature_fit=fit,
        feature_tune=tune,
        feature_hold_proxy=hold,
        perts_fit=np.asarray([f"F{i}" for i in range(6)]),
        perts_tune=np.asarray([f"T{i}" for i in range(3)]),
        perts_hold=np.asarray([f"H{i}" for i in range(2)]),
    )
    new_svd = rng.normal(size=(2, 64)).astype(np.float32)
    built = build_imputed_descriptors(path, new_svd)
    np.testing.assert_array_equal(built["feature_fit"], fit)
    np.testing.assert_array_equal(built["feature_tune"], tune)
    np.testing.assert_array_equal(
        built["feature_hold_proxy"][:, :64],
        hold[:, :64],
    )
    np.testing.assert_array_equal(
        built["feature_hold_proxy"][:, 64:128],
        new_svd,
    )
    np.testing.assert_array_equal(
        built["feature_hold_proxy"][:, 128:],
        hold[:, 128:],
    )
