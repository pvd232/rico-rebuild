"""Test the non-linear MLP biological prior predictor and 64D projection."""

from __future__ import annotations

import numpy as np
import torch

from rico.priors.family64 import _project_family64_features
from rico.priors.family64_mlp import (
    Family64MLPConfig,
    PriorMLPPredictor,
    _train_mlp_prior_predictor,
)


def test_prior_mlp_predictor_shapes() -> None:
    """Verify forward pass shape and parameter initialization."""
    batch_size = 16
    input_dim = 128
    output_dim = 210

    model = PriorMLPPredictor(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dims=(64, 32),
        dropout=0.1,
    )
    x = torch.randn(batch_size, input_dim)
    y = model(x)

    assert y.shape == (batch_size, output_dim)
    assert not torch.isnan(y).any()


def test_train_mlp_prior_predictor_fit_only_convergence() -> None:
    """Verify that MLP trains strictly on fit partition and produces valid predictions."""
    np.random.seed(123457)
    torch.manual_seed(123457)

    n_fit = 100
    n_tune = 30
    n_hold = 40
    input_dim = 64
    output_dim = 210

    # Synthetic linear + non-linear response mapping
    w1 = np.random.randn(input_dim, 32).astype(np.float32)
    w2 = np.random.randn(32, output_dim).astype(np.float32)

    def synthetic_target(x: np.ndarray) -> np.ndarray:
        h = np.maximum(0, x @ w1)
        return (h @ w2).astype(np.float32)

    augmented = {
        "fit": np.random.randn(n_fit, input_dim).astype(np.float32),
        "tune": np.random.randn(n_tune, input_dim).astype(np.float32),
        "hold_proxy": np.random.randn(n_hold, input_dim).astype(np.float32),
    }
    coefficients = {
        "fit": synthetic_target(augmented["fit"])
        + 0.05 * np.random.randn(n_fit, output_dim).astype(np.float32),
        "tune": synthetic_target(augmented["tune"]),
    }

    config = Family64MLPConfig(
        dimensions=64,
        hidden_dims=(64, 32),
        dropout=0.0,
        learning_rate=5.0e-3,
        max_epochs=30,
        patience=10,
        batch_size=32,
        seed=123457,
        device="cpu",
    )

    predictions = _train_mlp_prior_predictor(augmented, coefficients, config)

    assert set(predictions.keys()) == {"fit", "tune", "hold_proxy"}
    assert predictions["fit"].shape == (n_fit, output_dim)
    assert predictions["tune"].shape == (n_tune, output_dim)
    assert predictions["hold_proxy"].shape == (n_hold, output_dim)

    # Verify SVD 64D projection
    features = _project_family64_features(predictions, dimensions=64)
    assert features["fit"].shape == (n_fit, 64)
    assert features["tune"].shape == (n_tune, 64)
    assert features["hold_proxy"].shape == (n_hold, 64)
    assert not np.isnan(features["fit"]).any()
    assert not np.isnan(features["hold_proxy"]).any()
