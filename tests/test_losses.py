"""Unit tests for stateless loss functions."""

from __future__ import annotations

import torch
import pytest

from rico.losses.functions import (
    cosine_similarity_loss,
    hopfield_dual_kl_loss,
    mse_response_loss,
    pearson_delta_loss,
)


def test_pearson_delta_loss_properties() -> None:
    """Verify Pearson Delta loss gradient flow, perfect correlation, and inverse correlation."""
    torch.manual_seed(42)
    x = torch.randn(10, 50, requires_grad=True)
    y = x.clone().detach() * 2.0 + 1.0  # Perfect positive correlation

    loss_zero = pearson_delta_loss(x, y)
    assert torch.isclose(loss_zero, torch.tensor(0.0), atol=1e-5)

    # Negative correlation
    y_neg = -x.clone().detach()
    loss_two = pearson_delta_loss(x, y_neg)
    assert torch.isclose(loss_two, torch.tensor(2.0), atol=1e-5)

    # Gradient flow
    z = torch.randn(10, 50)
    loss = pearson_delta_loss(x, z)
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert (x.grad.abs() > 0).any()


def test_cosine_similarity_loss_properties() -> None:
    """Verify Cosine Similarity loss properties."""
    torch.manual_seed(42)
    x = torch.randn(10, 50, requires_grad=True)
    y = x.clone().detach()

    loss_zero = cosine_similarity_loss(x, y)
    assert torch.isclose(loss_zero, torch.tensor(0.0), atol=1e-5)

    z = torch.randn(10, 50)
    loss = cosine_similarity_loss(x, z)
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_mse_response_loss_properties() -> None:
    """Verify MSE loss properties."""
    x = torch.randn(10, 50, requires_grad=True)
    y = torch.randn(10, 50)
    loss = mse_response_loss(x, y)
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_hopfield_dual_kl_loss_properties() -> None:
    """Verify Hopfield dual KL loss properties."""
    torch.manual_seed(42)
    logits = torch.randn(10, 10, requires_grad=True)
    target = torch.softmax(torch.randn(10, 10), dim=1)
    bank_logits = torch.randn(10, 10, requires_grad=True)
    bank_target = torch.softmax(torch.randn(10, 10), dim=1)

    loss = hopfield_dual_kl_loss(logits, target, bank_logits, bank_target, bank_weight=0.8)
    loss.backward()
    assert logits.grad is not None
    assert bank_logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.isfinite(bank_logits.grad).all()
