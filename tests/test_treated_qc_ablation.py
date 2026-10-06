"""Check that changing OT anchors leaves the observed evaluation targets intact."""

import numpy as np
import pytest

from tools.run_treated_qc_ablation import replace_anchors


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
