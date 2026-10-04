from __future__ import annotations

import numpy as np
import torch

from rico.domain.graph_refine import (
    GraphFamilyRefiner,
    replace_family_block,
    standardize_refined_family,
)


def test_graph_refiner_shapes() -> None:
    torch.manual_seed(0)
    model = GraphFamilyRefiner(coefficient_dim=17, layers=2, heads=4)
    family = torch.randn(12, 64)
    neighbors = torch.randint(0, 12, (12, 5))
    edges = torch.randn(12, 5, 3)
    state, coefficients = model(family, neighbors, edges)
    assert state.shape == (12, 64)
    assert coefficients.shape == (12, 17)


def test_refined_family_standardization() -> None:
    rng = np.random.default_rng(1)
    states = {
        "fit": rng.normal(size=(8, 64)).astype(np.float32),
        "tune": rng.normal(size=(4, 64)).astype(np.float32),
        "hold": rng.normal(size=(3, 64)).astype(np.float32),
    }
    refined = standardize_refined_family(states, scale=1.4)
    train = np.concatenate((refined["fit"], refined["tune"]), axis=0)
    np.testing.assert_allclose(train.mean(axis=0), 0.0, atol=2e-5)
    np.testing.assert_allclose(train.std(axis=0), 1.4, atol=2e-5)


def test_replace_family_block_preserves_frozen_first_128(tmp_path) -> None:
    rng = np.random.default_rng(2)
    fit = rng.normal(size=(7, 192)).astype(np.float32)
    tune = rng.normal(size=(3, 192)).astype(np.float32)
    hold = rng.normal(size=(2, 192)).astype(np.float32)
    path = tmp_path / "descriptors.npz"
    np.savez_compressed(
        path,
        feature_fit=fit,
        feature_tune=tune,
        feature_hold_proxy=hold,
        perts_fit=np.asarray([f"F{i}" for i in range(7)]),
        perts_tune=np.asarray([f"T{i}" for i in range(3)]),
        perts_hold=np.asarray([f"H{i}" for i in range(2)]),
    )
    refined = {
        "fit": rng.normal(size=(7, 64)).astype(np.float32),
        "tune": rng.normal(size=(3, 64)).astype(np.float32),
        "hold": rng.normal(size=(2, 64)).astype(np.float32),
    }
    built = replace_family_block(path, refined)
    np.testing.assert_array_equal(built["feature_fit"][:, :128], fit[:, :128])
    np.testing.assert_array_equal(built["feature_tune"][:, :128], tune[:, :128])
    np.testing.assert_array_equal(built["feature_hold_proxy"][:, :128], hold[:, :128])
    np.testing.assert_array_equal(built["feature_fit"][:, 128:], refined["fit"])
