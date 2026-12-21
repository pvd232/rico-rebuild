from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rico.metrics.correlation import response_row_correlation_mean
from rico.metrics.pearson import pearson_delta_torch, pearson_rows
from rico.metrics.pearson_delta import saved_pearson_delta
from rico.metrics.reconstruction_mse import reconstruction_mse
from tests.stage_inputs import LocalInput


def test_each_perturbation_has_equal_weight() -> None:
    """The tiny profile has squared norm 5e-9, so its score is 0.5."""
    x = np.array([[-5e-5, 5e-5], [2.0, 2.0], [1.0, 3.0]])
    np.testing.assert_allclose(pearson_rows(x, x).numpy(), [0.5, 0.0, 1.0])
    assert pearson_delta_torch(x, x) == pytest.approx(0.5)


def test_score_matches_independent_correlations() -> None:
    rng = np.random.default_rng(17)
    x, y = rng.normal(size=(2, 7, 11))
    expected = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(x, y)])
    assert pearson_delta_torch(x, y) == pytest.approx(expected, abs=1e-12)


def test_response_correlation_keeps_float64_inputs_unchanged() -> None:
    from_values = np.array([[1.0, 2.0, 4.0], [5.0, 5.0, 5.0]])
    to_values = np.array([[4.0, 1.0, 3.0], [6.0, 6.0, 6.0]])
    before = (from_values.copy(), to_values.copy())
    score = response_row_correlation_mean(from_values, to_values)
    assert np.isfinite(score)
    np.testing.assert_array_equal(from_values, before[0])
    np.testing.assert_array_equal(to_values, before[1])


def test_file_score_matches_checkpoint_score_and_rejects_missing_values(
    tmp_path: Path,
) -> None:
    """Reopen the saved evaluation output under VIPER's predictions binding."""
    path = tmp_path / "prediction.npz"
    target = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    prediction = np.array([[1.0, 3.0, 5.0], [0.0, 1.0, 0.0]])
    np.savez(path, prediction=prediction, target=target)
    assert saved_pearson_delta(LocalInput(path)) == pearson_delta_torch(
        prediction, target
    )
    assert reconstruction_mse(prediction, target) == pytest.approx(15 / 6)
    prediction[0, 0] = np.nan
    np.savez(path, prediction=prediction, target=target)
    with pytest.raises(ValueError, match="finite"):
        saved_pearson_delta(LocalInput(path))
    with pytest.raises(ValueError, match="finite"):
        reconstruction_mse(prediction, target)
