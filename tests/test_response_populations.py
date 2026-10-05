"""Verify original treated-cell reconstruction and current-control anchoring."""

from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from rico.domain import response_populations as populations
from rico.domain.control_state import PerturbationSplitOrder


def test_shared_model_targets_use_original_treated_means() -> None:
    """Both models share original responses; QC responses serve only control fitting."""
    historical = np.asarray([[4.0, 7.0]])
    current = np.asarray([[3.0, 5.0]])
    matched = np.asarray([[1.0, 2.0]])
    result = populations.population_responses(
        historical, current, matched, np.asarray([0.5, 1.0])
    )
    np.testing.assert_array_equal(result["residuals"], [[3.0, 5.0]])
    np.testing.assert_array_equal(result["control_residuals"], [[2.0, 3.0]])
    np.testing.assert_array_equal(result["global_control_truth"], [[3.5, 6.0]])
    assert "current_truth" not in result
    assert set(result) == {"residuals", "global_control_truth", "control_residuals"}
    with pytest.raises(ValueError, match="population axes"):
        populations.population_responses(
            historical, current[:, :1], matched, np.zeros(2)
        )


def test_original_cell_rebuild_restores_qc_excluded_fit_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recover the second FIT cell and preserve HOLD exclusion through transport."""
    counts = np.asarray(
        [[2, 1, 3], [1, 3, 2], [2, 4, 3], [8, 1, 1], [1, 7, 2], [np.nan] * 3],
        np.float32,
    )
    names = ["c0", "c1", "f0", "f1", "t0", "h0"]
    labels = ["non-targeting", "non-targeting", "F", "F", "T", "H"]
    genes = ["g0", "g1", "g2"]
    observation = pd.DataFrame({"gene": labels}, index=pd.Index(names))
    variables = pd.DataFrame(index=pd.Index(genes))
    raw = ad.AnnData(
        counts,
        obs=observation,
        var=variables,
    )
    raw_path = tmp_path / "raw.h5ad"
    raw.write_h5ad(raw_path)
    legal = np.asarray([0, 1, 2, 4], dtype=np.int64)
    normalized = populations.normalize_original_counts(counts[legal])
    slim = ad.AnnData(
        normalized, obs=observation.iloc[legal].copy(), var=variables.copy()
    )
    slim_path = tmp_path / "slim.h5ad"
    slim.write_h5ad(slim_path)
    state = SimpleNamespace(
        cell_ids=np.asarray(names)[legal],
        split_labels=np.asarray(["control", "control", "fit", "tune"]),
        coefficients=normalized[:, :2].copy(),
    )
    bank = SimpleNamespace(programs=np.eye(2, dtype=np.float32), gene_ids=("g0", "g1"))
    monkeypatch.setattr(populations, "_load_control_state", lambda *_: state)
    monkeypatch.setattr(populations, "_load_program_bank", lambda *_: bank)
    matched_path = tmp_path / "matched.npz"
    anchors = np.repeat(normalized[:2].mean(0, keepdims=True), 2, axis=0)
    np.savez(
        matched_path,
        perturbation_labels=np.asarray(["F", "T"]),
        response_gene_ids=np.asarray(genes),
        matched_control_means=anchors,
        treated_means=normalized[2:],
    )
    cells_path = tmp_path / "mil_cells.npy"
    result = populations.build_response_populations(
        raw_atlas_path=raw_path,
        slim_atlas_path=slim_path,
        control_state_path=tmp_path / "state.npz",
        control_state_metadata_path=tmp_path / "state.json",
        control_program_bank_path=tmp_path / "bank.npz",
        control_program_bank_metadata_path=tmp_path / "bank.json",
        matched_residuals_path=matched_path,
        partitions=PerturbationSplitOrder(fit=("F",), tune=("T",), hold=("H",)),
        cell_residuals_destination=cells_path,
        device="cpu",
    )
    np.testing.assert_array_equal(result["residual_cell_ids"], ["f0", "f1"])
    np.testing.assert_array_equal(result["cell_offsets"], [0, 2])
    historical = populations.normalize_original_counts(counts[2:4]).mean(0)
    np.testing.assert_allclose(
        result["residuals"][0], historical - anchors[0], rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        np.load(cells_path).mean(0), result["residuals"][0], rtol=1e-6, atol=1e-6
    )
    assert not np.array_equal(result["residuals"][0], result["control_residuals"][0])
    assert np.isfinite(np.load(cells_path)).all()
