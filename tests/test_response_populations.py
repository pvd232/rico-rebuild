"""Verify original treated-cell reconstruction and current-control anchoring."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from rico.config import ControlStateProjectionConfig, MatchedControlTransportConfig
from rico.domain import response_populations as populations
from rico.domain.control_state import PerturbationSplitOrder
from tests.stage_inputs import LocalInput


def test_shared_model_targets_use_original_treated_means() -> None:
    """Both models and control supervision share the original treated response."""
    historical = np.asarray([[4.0, 7.0]])
    matched = np.asarray([[1.0, 2.0]])
    result = populations.population_responses(
        historical, matched, np.asarray([0.5, 1.0])
    )
    np.testing.assert_array_equal(result["residuals"], [[3.0, 5.0]])
    np.testing.assert_array_equal(result["global_control_truth"], [[3.5, 6.0]])
    assert "current_truth" not in result
    assert set(result) == {"residuals", "global_control_truth"}
    with pytest.raises(ValueError, match="population axes"):
        populations.population_responses(historical, matched[:, :1], np.zeros(2))


def test_all_treated_ot_restores_fit_and_tune_without_recentering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transport both treated populations, retain QC controls and keep HOLD unread."""
    counts = np.asarray(
        [
            [2, 1, 3],
            [1, 3, 2],
            [9, 1, 1],
            [2, 4, 3],
            [8, 1, 1],
            [1, 7, 2],
            [7, 2, 1],
            [np.nan] * 3,
        ],
        np.float32,
    )
    names = ["c0", "c1", "excluded_control", "f0", "f1", "t0", "t1", "h0"]
    labels = ["non-targeting"] * 3 + ["F", "F", "T", "T", "H"]
    genes = ["g0", "g1", "g2"]
    observation = pd.DataFrame({"gene": labels}, index=pd.Index(names))
    variables = pd.DataFrame(index=pd.Index(genes))
    raw_path = tmp_path / "raw.h5ad"
    ad.AnnData(counts, obs=observation, var=variables).write_h5ad(raw_path)
    legal = np.asarray([0, 1, 3, 5], dtype=np.int64)
    normalized = populations.normalize_original_counts(counts[legal])
    slim_path = tmp_path / "slim.h5ad"
    ad.AnnData(
        normalized,
        obs=observation.iloc[[int(i) for i in legal]].copy(),
        var=variables.copy(),
    ).write_h5ad(slim_path)
    state = SimpleNamespace(
        cell_ids=np.asarray(names)[legal],
        split_labels=np.asarray(["control", "control", "fit", "tune"]),
        coefficients=normalized[:, :2].copy(),
        gene_ids=np.asarray(["g0", "g1"]),
        metadata=SimpleNamespace(program_bank_sha256="a" * 64),
    )
    bank = SimpleNamespace(
        metadata=SimpleNamespace(programs_sha256="a" * 64),
        programs=np.eye(2, dtype=np.float32),
        gene_ids=("g0", "g1"),
    )
    monkeypatch.setattr(populations, "_load_control_state", Mock(return_value=state))
    monkeypatch.setattr(populations, "_load_program_bank", Mock(return_value=bank))
    # Each treated cell receives the expression profile of one control.
    transport = Mock(
        return_value=SimpleNamespace(
            plan=torch.eye(2), maximum_scaling_update=torch.tensor(1e-6)
        )
    )
    monkeypatch.setattr(populations, "_sinkhorn_plan", transport)
    cells_path = tmp_path / "mil_cells.npy"
    build = partial(
        populations.build_response_populations,
        raw_atlas_path=LocalInput(raw_path),
        slim_atlas_path=LocalInput(slim_path),
        control_state_path=tmp_path / "state.npz",
        control_state_metadata_path=tmp_path / "state.json",
        control_program_bank_path=tmp_path / "bank.npz",
        control_program_bank_metadata_path=tmp_path / "bank.json",
        response_gene_ids=tuple(genes),
        partitions=PerturbationSplitOrder(fit=("F",), tune=("T",), hold=("H",)),
        cell_residuals_destination=cells_path,
        device="cpu",
    )
    bank.metadata.programs_sha256 = "b" * 64
    with pytest.raises(ValueError, match="different bases"):
        build()
    transport.assert_not_called()
    bank.metadata.programs_sha256 = state.metadata.program_bank_sha256
    result = build()
    assert transport.call_count == 2
    np.testing.assert_array_equal(result["transport_converged"], [True, True])
    np.testing.assert_allclose(result["transport_maximum_scaling_update"], [1e-6, 1e-6])
    assert all(call.args[0].shape == (2, 2) for call in transport.call_args_list)
    assert result["restored_cell_count"] == 2
    np.testing.assert_array_equal(result["residual_cell_ids"], ["f0", "f1"])
    np.testing.assert_array_equal(result["cell_offsets"], [0, 2])
    anchor = normalized[:2].mean(0)
    all_treated = populations.normalize_original_counts(counts[3:7])
    np.testing.assert_allclose(
        result["matched_control_means"], np.stack([anchor, anchor]), atol=1e-6
    )
    np.testing.assert_allclose(
        result["residuals"], all_treated.reshape(2, 2, 3).mean(1) - anchor, atol=1e-6
    )
    assert "control_residuals" not in result
    np.testing.assert_allclose(
        np.load(cells_path), all_treated[:2] - normalized[:2], atol=1e-6
    )
    np.testing.assert_allclose(
        np.load(cells_path).mean(0), result["residuals"][0], atol=1e-6
    )
    np.testing.assert_allclose(
        result["global_control_truth"],
        all_treated.reshape(2, 2, 3).mean(1)
        - normalized[:2].astype(np.float64).mean(0),
        atol=1e-6,
    )
    assert np.isfinite(result["residuals"]).all()

    # Assign every treated cell to c0 so that the two control averages
    # differ. Changing subtraction must affect both means and FIT cells.
    transport.return_value = SimpleNamespace(
        plan=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        maximum_scaling_update=torch.tensor(0.1),
    )
    solver = Mock(wraps=populations.solve_dense_nnls_tensor)
    monkeypatch.setattr(populations, "solve_dense_nnls_tensor", solver)
    whiten = Mock(wraps=populations._whiten_on_controls)
    monkeypatch.setattr(populations, "_whiten_on_controls", whiten)
    config = MatchedControlTransportConfig(whiten=False, epsilon=0.25)
    matched = build(
        transport=config,
        projection=ControlStateProjectionConfig(max_iterations=75, tolerance=1e-4),
    )
    assert transport.call_args.args[-1] == config
    np.testing.assert_array_equal(matched["transport_converged"], [False, False])
    assert matched["transport_convergence_tolerance"] == config.convergence_tolerance
    assert solver.call_args.kwargs["max_iterations"] == 75
    assert solver.call_args.kwargs["tolerance"] == 1e-4
    whiten.assert_not_called()
    np.testing.assert_allclose(
        np.load(cells_path), all_treated[:2] - normalized[0], atol=1e-6
    )
    assert not np.allclose(matched["residuals"], matched["global_control_truth"])
    transport.reset_mock()
    solver.reset_mock()
    global_response = build(transport=None)
    transport.assert_not_called()
    solver.assert_not_called()
    np.testing.assert_allclose(np.load(cells_path), all_treated[:2] - anchor, atol=1e-6)
    np.testing.assert_array_equal(
        global_response["residuals"], matched["global_control_truth"]
    )
    np.testing.assert_array_equal(
        global_response["global_control_truth"], matched["global_control_truth"]
    )
    assert global_response["control_subtraction"] == "global"
    assert "matched_control_means" not in global_response
    assert "transport_converged" not in global_response


def test_sequential_control_read_preserves_requested_order(tmp_path: Path) -> None:
    """Read unsorted controls across dense blocks with a reversed gene axis."""
    path = tmp_path / "atlas.h5ad"
    values = np.arange(9000 * 3, dtype=np.float32).reshape(9000, 3)
    with h5py.File(path, "w") as archive:
        archive.create_dataset("X", data=values)
        obs = archive.create_group("obs")
        obs.create_dataset("_index", data=np.arange(9000).astype("S"))
        var = archive.create_group("var")
        var.create_dataset("_index", data=np.asarray(["a", "b", "c"], dtype="S"))
    rows = np.asarray([8999, 2, 8191, 8192], dtype=np.int64)
    observed = populations.read_control_expression(path, rows, ("c", "a"))
    np.testing.assert_array_equal(observed, values[rows][:, [2, 0]])
