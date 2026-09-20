"""Unit tests for End-to-End Hopfield Network architecture and gradient flow."""

from __future__ import annotations

import torch
import pytest

from rico.domain.e2e_hopfield import (
    EndToEndHopfieldNetwork,
    EndToEndHopfieldTrainingConfig,
)
from rico.losses.functions import pearson_delta_loss, cosine_similarity_loss, mse_response_loss


def test_e2e_hopfield_forward_and_gradient_flow() -> None:
    """Verify End-to-End Hopfield network produces predictions and backprops to encoder."""
    torch.manual_seed(42)
    in_dim = 147
    hidden_dim = 64
    latent_dim = 32
    num_queries = 8
    num_memory = 20
    response_dim = 100

    model = EndToEndHopfieldNetwork(in_dim=in_dim, hidden_dim=hidden_dim, latent_dim=latent_dim)

    query_features = torch.randn(num_queries, in_dim)
    memory_features = torch.randn(num_memory, in_dim)
    memory_values = torch.randn(num_memory, response_dim)
    target_responses = torch.randn(num_queries, response_dim)

    # Forward retrieval
    preds, weights, logits = model.forward_retrieval(
        query_features,
        memory_features,
        memory_values,
        temperature=0.05,
        topk=10,
    )

    assert preds.shape == (num_queries, response_dim)
    assert weights.shape == (num_queries, num_memory)
    assert logits.shape == (num_queries, num_memory)
    assert torch.isclose(weights.sum(dim=1), torch.ones(num_queries), atol=1e-5).all()

    # Compute loss and verify gradients reach encoder parameters
    loss = pearson_delta_loss(preds, target_responses)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Gradient missing for {name}"
        assert torch.isfinite(param.grad).all(), f"Gradient non-finite for {name}"
        assert (param.grad.abs() > 0).any(), f"Gradient zero for {name}"


def test_e2e_hopfield_self_masking() -> None:
    """Verify self-masking sets diagonal attention to zero during fit-to-fit retrieval."""
    torch.manual_seed(42)
    model = EndToEndHopfieldNetwork(in_dim=32, hidden_dim=32, latent_dim=16)
    features = torch.randn(10, 32)
    values = torch.randn(10, 50)

    _, weights, logits = model.forward_retrieval(
        features,
        features,
        values,
        temperature=0.1,
        mask_self=True,
    )

    # Diagonal logits should be extremely negative (-1e9)
    diag_logits = torch.diagonal(logits)
    assert (diag_logits < -1e8).all()

    # Diagonal weights should be effectively zero
    diag_weights = torch.diagonal(weights)
    assert (diag_weights < 1e-6).all()
