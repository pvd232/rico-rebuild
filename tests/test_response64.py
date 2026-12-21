"""Regression checks for the optional supervised Response64 experiment."""

import torch

from rico.domain.mil.response64 import SupervisedIdentity, initialize, scaled


def test_initialization_uses_only_fit_and_matches_dual_form() -> None:
    rng = torch.Generator().manual_seed(4)
    x = torch.randn((12, 21), generator=rng, dtype=torch.float64)
    y = torch.randn((8, 4), generator=rng, dtype=torch.float64)
    a, w = initialize(x, y)
    design = (x - x[:8].mean(0)) / x[:8].std(0, unbiased=False)
    k = design @ design[:8].T
    k = k / torch.linalg.eigvalsh(k[:8])[-1]
    expected = (2 * k - k @ k[:8]) @ (y - y.mean(0))
    torch.testing.assert_close(scaled(a @ w, 8), scaled(expected, 8).float())
    x[8:] *= 100
    b, v = initialize(x, y)
    assert torch.equal(a[:8], b[:8]) and torch.equal(w, v)


def test_reliability_only_adjusts_the_residual_at_scoring() -> None:
    layer = SupervisedIdentity(
        dict(
            annotations=torch.eye(3),
            weight=torch.eye(3),
            bank=torch.eye(3),
            reliability=torch.tensor([1.0, 0.5, 0.75]),
        ),
        torch.eye(3),
    )
    weights = torch.tensor([[0.5, 0.5, 0.0]], requires_grad=True)
    base = torch.ones_like(weights)
    raw = layer.correct(base, weights, adjusted=False)
    torch.testing.assert_close(raw, base + 0.75 * weights)
    adjusted = layer.correct(base, weights, adjusted=True)
    torch.testing.assert_close(adjusted, base + torch.tensor([[0.5, 0.25, 0.0]]))
    raw.sum().backward()
    assert weights.grad is not None
    torch.testing.assert_close(weights.grad, 0.75 * torch.ones_like(weights))
