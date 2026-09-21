from __future__ import annotations

import numpy as np
import pytest
import torch

from rico.eval.metrics import (
    NUMPY_PEARSON_DELTA_EVALUATOR,
    TORCH_PEARSON_DELTA_EVALUATOR,
    pearson_delta,
    pearson_delta_torch,
    score_pearson_delta,
)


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
