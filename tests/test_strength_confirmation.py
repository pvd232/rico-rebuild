"""Verify that fresh partitions cannot leak confirmation responses into features."""

import numpy as np
import torch

from rico.research.response_objective.strength_confirmation import (
    fitted_features,
    partitions,
)


def test_confirmation_folds_are_disjoint_and_complete() -> None:
    """Every perturbation is scored once and all inner partitions are disjoint."""
    split = partitions(1427)
    np.testing.assert_array_equal(
        np.sort(np.concatenate([r["hold"] for r in split])), np.arange(1427)
    )
    for rows in split:
        assert not set(rows["fit"]) & set(rows["tune"])
        assert not set(rows["fit"]) & set(rows["hold"])
        assert not set(rows["tune"]) & set(rows["hold"])
        np.testing.assert_array_equal(
            np.sort(np.concatenate(list(rows.values()))), np.arange(1427)
        )


def test_confirmation_response_cannot_change_fitted_features() -> None:
    """Mutating held responses cannot change decoder, keys, or any identity row."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(153)
    raw = rng.normal(size=(270, 12)).astype(np.float32)
    matched = rng.normal(size=(270, 260)).astype(np.float32)
    rows = {
        "fit": np.arange(230),
        "tune": np.arange(230, 250),
        "hold": np.arange(250, 270),
    }
    widths = {"gene_family": 3, "ppi_spectral": 3, "grn_ppr_src": 3, "corum": 3}
    first = fitted_features(raw, matched, rows, widths, device="cpu")
    modified = matched.copy()
    modified[rows["hold"]] = rng.normal(size=(20, 260)) * 100
    second = fitted_features(raw, modified, rows, widths, device="cpu")
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
