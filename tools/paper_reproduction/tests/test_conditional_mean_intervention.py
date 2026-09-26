"""Verify conditional reconstruction averaging does not change its expected gradient."""

import torch

from tools.paper_reproduction.sprints.conditional_mean_intervention import ARMS, STEPS


def test_mean_squared_error_gradient_identity() -> None:
    """Within fixed predictor covariates, residual noise contributes no expected gradient."""
    torch.manual_seed(4)
    target = torch.randn(11, 7, dtype=torch.float64)
    prediction = torch.randn(7, dtype=torch.float64, requires_grad=True)
    individual = (prediction - target).square().sum(-1).mean()
    conditional = (prediction - target.mean(0)).square().sum()
    variance = (target - target.mean(0)).square().sum(-1).mean()
    torch.testing.assert_close(
        individual, conditional + variance, rtol=1e-12, atol=1e-12
    )
    (g1,) = torch.autograd.grad(individual, prediction, retain_graph=True)
    (g2,) = torch.autograd.grad(conditional, prediction)
    torch.testing.assert_close(g1, g2, rtol=1e-12, atol=1e-12)


def test_conditional_means_preserve_distinct_control_groups() -> None:
    """One perturbation in two different control batches is not incorrectly merged."""
    keys = torch.tensor([[1, 0], [1, 1], [1, 0], [2, 1]])
    pairs, inverse = torch.unique(keys, dim=0, return_inverse=True)
    means = torch.tensor([[2.0], [8.0], [11.0]])
    assert torch.equal(means[inverse], torch.tensor([[2.0], [8.0], [2.0], [11.0]]))
    assert len(pairs) == 3
    assert ARMS == ("single_cell_mse", "conditional_mean_mse") and STEPS == 1024
