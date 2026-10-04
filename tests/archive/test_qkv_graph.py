from __future__ import annotations

import numpy as np
import torch

from rico.domain.qkv_graph import (
    AsymmetricQKVRetriever,
    QKVGraphConfig,
    build_proxy_query_descriptors,
    qkv_training_loss,
)


def _features(rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, 192)).astype(np.float32)


def test_proxy_query_descriptors_preserve_deployable_blocks() -> None:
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


def test_asymmetric_retriever_shapes_and_normalizes_attention() -> None:
    torch.manual_seed(0)
    config = QKVGraphConfig(
        d_model=32,
        nhead=4,
        transformer_layers=1,
        feedforward_dim=64,
        latent_dim=24,
        topk=5,
        dropout=0.0,
    )
    model = AsymmetricQKVRetriever(config)
    query = torch.randn(3, 192)
    key = torch.randn(10, 192)

    q, k, weights, max_similarity = model.retrieval(query, key)

    assert q.shape == (3, 24)
    assert k.shape == (10, 24)
    assert weights.shape == (3, 10)
    assert max_similarity.shape == (3, 1)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(3))


def test_qkv_training_loss_is_finite() -> None:
    torch.manual_seed(0)
    config = QKVGraphConfig(
        d_model=32,
        nhead=4,
        transformer_layers=1,
        feedforward_dim=64,
        latent_dim=24,
        topk=5,
        dropout=0.0,
    )
    model = AsymmetricQKVRetriever(config)
    query = torch.randn(10, 192)
    key = torch.randn(10, 192)
    coefficients = torch.randn(10, 16)

    loss, parts = qkv_training_loss(
        model,
        query_features=query,
        key_features=key,
        coefficients=coefficients,
        config=config,
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())
