"""Check that changing OT anchors leaves the observed evaluation targets intact."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from tools.run_treated_qc_ablation import read_control_expression, replace_anchors


def test_sequential_control_read_preserves_requested_order(tmp_path: Path) -> None:
    """Read unsorted controls across chunk boundaries with a reversed gene axis."""
    path = tmp_path / "atlas.h5ad"
    values = np.arange(9000 * 3, dtype=np.float32).reshape(9000, 3)
    with h5py.File(path, "w") as archive:
        archive.create_dataset("X", data=values)
        obs = archive.create_group("obs")
        obs.create_dataset("_index", data=np.arange(9000).astype("S"))
        var = archive.create_group("var")
        var.create_dataset("_index", data=np.asarray(["a", "b", "c"], dtype="S"))
    rows = np.asarray([8999, 2, 8191, 8192], dtype=np.int64)
    observed = read_control_expression(path, rows, ("c", "a"))
    np.testing.assert_array_equal(observed, values[rows][:, [2, 0]])


def test_anchor_change_preserves_truth_and_matches_cell_mean() -> None:
    """Shift population and cell residuals together without changing scoring truth."""
    treated = np.asarray([[2.0, 4.0], [4.0, 6.0]], dtype=np.float32)
    old = np.asarray([[1.0, 2.0]], dtype=np.float32)
    new = np.asarray([[1.5, 3.0]], dtype=np.float32)
    truth = treated.mean(0, keepdims=True) - np.asarray([[0.5, 1.0]])
    values = {
        "residuals": treated.mean(0, keepdims=True) - old,
        "control_residuals": np.asarray([[2.5, 4.5]]) - old,
        "global_control_truth": truth,
        "residual_cell_ids": np.asarray(["one", "two"]),
    }
    candidate = replace_anchors(values, old, new)
    np.testing.assert_array_equal(candidate["global_control_truth"], truth)
    np.testing.assert_array_equal(
        candidate["residual_cell_ids"], values["residual_cell_ids"]
    )
    np.testing.assert_allclose(
        candidate["residuals"], treated.mean(0, keepdims=True) - new
    )
    shifted_cells = treated - old + old - new
    np.testing.assert_allclose(
        candidate["residuals"], shifted_cells.mean(0, keepdims=True)
    )
    np.testing.assert_allclose(
        candidate["control_residuals"], np.asarray([[2.5, 4.5]]) - new
    )
    np.testing.assert_array_equal(
        values["residuals"], treated.mean(0, keepdims=True) - old
    )


def test_anchor_change_rejects_mismatched_axes() -> None:
    """Reject anchors that cannot align to the saved perturbation and gene axes."""
    with pytest.raises(ValueError, match="axes differ"):
        replace_anchors(
            {"residuals": np.ones((2, 3))}, np.ones((2, 3)), np.ones((3, 2))
        )
