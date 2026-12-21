from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rico.metrics.correlation import response_row_correlation_mean
from rico.metrics.pearson import (
    NUMPY_PEARSON_DELTA_EVALUATOR,
    TORCH_PEARSON_DELTA_EVALUATOR,
    pearson_delta,
    pearson_delta_torch,
    score_pearson_delta,
)
from rico.metrics.pearson_delta import saved_pearson_delta
from rico.metrics.reconstruction_mse import reconstruction_mse
from tests.stage_inputs import LocalInput


def test_torch_pearson_delta_matches_numpy_on_cpu() -> None:
    rng = np.random.default_rng(17)
    prediction = rng.normal(size=(7, 11)).astype(np.float32)
    truth = rng.normal(size=(7, 11)).astype(np.float32)

    observed = pearson_delta_torch(prediction, truth, device="cpu")

    np.testing.assert_allclose(
        observed,
        pearson_delta(prediction, truth),
        rtol=1.0e-8,
        atol=1.0e-10,
    )


def test_auto_pearson_delta_selects_recognized_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prediction = np.array([[1.0, 2.0, 4.0]], dtype=np.float32)
    truth = np.array([[1.0, 3.0, 5.0]], dtype=np.float32)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    score, evaluator, device = score_pearson_delta(prediction, truth)

    assert np.isfinite(score)
    assert evaluator == NUMPY_PEARSON_DELTA_EVALUATOR
    assert device == "cpu"


def test_explicit_torch_pearson_delta_uses_torch_evaluator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prediction = np.array([[1.0, 2.0, 4.0]], dtype=np.float32)
    truth = np.array([[1.0, 3.0, 5.0]], dtype=np.float32)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    score, evaluator, device = score_pearson_delta(
        prediction,
        truth,
        evaluator=TORCH_PEARSON_DELTA_EVALUATOR,
    )

    assert np.isfinite(score)
    assert evaluator == TORCH_PEARSON_DELTA_EVALUATOR
    assert device == "cpu"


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
