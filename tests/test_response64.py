"""The RR intervention affects only the residual branch."""

import torch

from rico.domain.mil.response64 import correct


def test_original_prediction_is_preserved_without_the_residual() -> None:
    y = torch.eye(3)
    assert correct(y, y, None, adjusted=True) is y


def test_reliability_only_adjusts_the_residual_at_scoring() -> None:
    residual = dict(bank=torch.eye(3), reliability=torch.tensor([1.0, 0.5, 0.75]))
    weights = torch.tensor([[0.5, 0.5, 0.0]], requires_grad=True)
    base = torch.ones_like(weights)
    raw = correct(base, weights, residual, adjusted=False)
    torch.testing.assert_close(raw, base + 0.75 * weights)
    adjusted = correct(base, weights, residual, adjusted=True)
    torch.testing.assert_close(adjusted, base + torch.tensor([[0.5, 0.25, 0.0]]))
    raw.sum().backward()
    assert weights.grad is not None
    torch.testing.assert_close(weights.grad, 0.75 * torch.ones_like(weights))
