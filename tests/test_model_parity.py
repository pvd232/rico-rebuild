"""Offline parity checks must expose prediction drift and identity mismatches."""

from pathlib import Path

import numpy as np
import pytest

from tools.check_model_parity import compare_arrays


def arrays(
    path: Path, prediction: np.ndarray, *, perts: tuple[str, str] = ("A", "B")
) -> None:
    np.savez(
        path,
        prediction=prediction,
        target=np.array([[1.0, 2.0, 4.0], [3.0, 1.0, 2.0]]),
        perts=perts,
        genes=("x", "y", "z"),
    )


def test_prediction_drift_is_reported_without_changing_targets(tmp_path: Path) -> None:
    left, right = tmp_path / "left.npz", tmp_path / "right.npz"
    prediction = np.array([[1.0, 2.0, 4.0], [3.0, 1.0, 2.0]], dtype=np.float32)
    arrays(left, prediction)
    arrays(right, prediction)
    assert compare_arrays(left, right)["exact"]
    prediction[0, 0] += 0.25
    arrays(right, prediction)
    result = compare_arrays(left, right)
    assert not result["exact"]
    assert result["max_absolute_error"] == 0.25
    assert result["candidate_pearson"] < result["reference_pearson"]


def test_identity_mismatch_and_nonfinite_prediction_fail(tmp_path: Path) -> None:
    left, right = tmp_path / "left.npz", tmp_path / "right.npz"
    prediction = np.array([[1.0, 2.0, 4.0], [3.0, 1.0, 2.0]], dtype=np.float32)
    arrays(left, prediction)
    arrays(right, prediction, perts=("B", "A"))
    with pytest.raises(AssertionError, match="perts"):
        compare_arrays(left, right)
    prediction[0, 0] = np.nan
    arrays(right, prediction)
    with pytest.raises(ValueError, match="finite"):
        compare_arrays(left, right)
