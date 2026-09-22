from __future__ import annotations

import numpy as np
import torch

from rico.domain.qkv_graph import (
    AsymmetricQKVGraphModel,
    QKVGraphConfig,
    build_proxy_query_descriptors,
    qkv_training_loss,
)


def _features(rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, 192)).astype(np.float32)


def test_proxy_query_descriptors_preserve_non_svd_blocks() -> None:
    fit = _features(12, 1)
    tune = _features(5, 2)
    hold = _features(4, 3)
    built = build_proxy_query_descriptors(
        fit,
        tune,
        hold,
        config=QKVGraphConfig(proxy_knn_k=4),
    )

    np.testing.assert_array_equal(built["fit"][:, :64], fit[:, :64])
    np.testing.assert_array_equal(built["fit"][:, 128:], fit[:, 128:])
    np.testing.assert_array_equal(built["tune"][:, :64], tune[:, :64])
    np.testing.assert_array_equal(built["tune"][:, 128:], tune[:, 128:])
    np.testing.assert_array_equal(built["hold"], hold)
    assert not np.array_equal(built["fit"][:, 64:128], fit[:, 64:128])


def test_qkv_model_forward_shapes() -> None:
    torch.manual_seed(0)
    config = QKVGraphConfig(
        d_model=32,
        nhead=4,
        transformer_layers=1,
        feedforward_dim=64,
        latent_dim=24,
        value_dim=20,
        topk=5,
        dropout=0.0,
    )
    model = AsymmetricQKVGraphModel(coefficient_dim=16, config=config)
    query = torch.randn(3, 192)
    key = torch.randn(10, 192)
    coefficients = torch.randn(10, 16)
    deltas = torch.randn(10, 30)
    decoder = torch.randn(30, 16)

    prediction, coefficient_prediction, weights = model(
        query,
        key,
        coefficients,
        deltas,
        decoder,
    )
    assert prediction.shape == (3, 30)
    assert coefficient_prediction.shape == (3, 16)
    assert weights.shape == (3, 10)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(3))


def test_qkv_training_loss_is_finite() -> None:
    torch.manual_seed(0)
    config = QKVGraphConfig(
        d_model=32,
        nhead=4,
        transformer_layers=1,
        feedforward_dim=64,
        latent_dim=24,
        value_dim=20,
        topk=5,
        dropout=0.0,
    )
    model = AsymmetricQKVGraphModel(coefficient_dim=16, config=config)
    query = torch.randn(10, 192)
    key = torch.randn(10, 192)
    coefficients = torch.randn(10, 16)
    deltas = torch.randn(10, 30)
    decoder = torch.randn(30, 16)

    loss, parts = qkv_training_loss(
        model,
        query_features=query,
        key_features=key,
        coefficients=coefficients,
        matched_deltas=deltas,
        response_decoder=decoder,
        config=config,
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())
