"""Verify gene-space gradient routing and donor-mixture accounting on small tensors."""

import copy

import torch

from rico.research.response_objective.radial_geometry import (
    donor_logit_gradient,
    flatten_gradients,
    gradient_components,
    mixture_metrics,
    mse_components,
    routed_objective,
)


def test_mse_components_and_mean_reduction() -> None:
    """The three cotangents reproduce autograd including batch/gene normalization."""
    torch.manual_seed(11)
    x = torch.randn(5, 13, dtype=torch.float64, requires_grad=True)
    y = torch.randn_like(x)
    parts = mse_components(x, y)
    expected = torch.autograd.grad((x - y).square().mean(), x)[0]
    torch.testing.assert_close(parts["full"], expected)
    torch.testing.assert_close(
        parts["mean"] + parts["radial"] + parts["angular"], expected
    )
    torch.testing.assert_close(
        (parts["radial"] * parts["angular"]).sum(1),
        torch.zeros(5, dtype=x.dtype),
        atol=1e-15,
        rtol=0,
    )
    torch.testing.assert_close(
        parts["angular"].sum(1), torch.zeros(5, dtype=x.dtype), atol=1e-15, rtol=0
    )


def test_softmax_pullback_temperature_and_self_exclusion() -> None:
    """Closed-form donor gradients match autograd with the actual similarity temperature."""
    torch.manual_seed(12)
    similarity = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
    values = torch.randn(4, 9, dtype=torch.float64)
    target = torch.randn_like(values)
    mask = torch.eye(4, dtype=torch.bool)
    p = (similarity.masked_fill(mask, -1e9) / 0.041).softmax(1)
    prediction = p @ values
    parts = mse_components(prediction, target)
    actual = torch.autograd.grad((prediction - target).square().mean(), similarity)[0]
    expected = donor_logit_gradient(p, values, parts["full"]) / 0.041
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-9)
    assert torch.count_nonzero(actual.diagonal()) == 0


def test_mixture_radius_and_mse_identities() -> None:
    """Donor magnitude times coherence equals mixture radius; MSE parts sum exactly."""
    torch.manual_seed(13)
    p = torch.randn(5, 7, dtype=torch.float64).softmax(1)
    values = torch.randn(7, 11, dtype=torch.float64)
    target = torch.randn(5, 11, dtype=torch.float64)
    metrics = mixture_metrics(p, values, target)
    torch.testing.assert_close(
        metrics["radius"], metrics["donor_mean_radius"] * metrics["coherence"]
    )
    torch.testing.assert_close(
        metrics["matched_MSE"],
        metrics["mean_MSE"] + metrics["radius_MSE"] + metrics["angle_MSE"],
    )
    assert bool((metrics["coherence"] <= 1 + 1e-12).all())


def test_zero_radius_has_finite_conservative_fallback() -> None:
    """An undefined pattern removes no radial gradient and preserves the full derivative."""
    prediction = torch.ones(2, 4, dtype=torch.float64, requires_grad=True)
    target = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64
    )
    parts = mse_components(prediction, target)
    assert bool(parts["zero_radius"].all())
    assert torch.count_nonzero(parts["radial"]) == 0
    torch.testing.assert_close(parts["mean"] + parts["angular"], parts["full"])
    assert all(bool(torch.isfinite(v).all()) for v in parts.values())


def test_routing_preserves_forward_value_and_declared_gradient() -> None:
    """Radial blocking retains KL, angular and mean terms; the norm control only scales MSE."""
    torch.manual_seed(14)
    logits = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    values = torch.randn(5, 7, dtype=torch.float64)
    target = torch.randn(3, 7, dtype=torch.float64)
    prediction = logits.softmax(1) @ values
    mse = (prediction - target).square().mean()
    kl = logits.square().mean()
    full = kl + 3 * mse
    vectors = gradient_components(prediction, target, (logits,))
    original = flatten_gradients(
        torch.autograd.grad(full, (logits,), retain_graph=True)
    )
    blocked, _ = routed_objective(
        full, mse, prediction, target, 3.0, "no_radial", vectors
    )
    actual = flatten_gradients(
        torch.autograd.grad(blocked, (logits,), retain_graph=True)
    )
    assert torch.equal(blocked, full)
    torch.testing.assert_close(actual, original - 3 * vectors["radial"])
    control, record = routed_objective(
        full, mse, prediction, target, 3.0, "mse_norm_matched", vectors
    )
    control_gradient = flatten_gradients(
        torch.autograd.grad(control, (logits,), retain_graph=True)
    )
    assert torch.equal(control, full)
    torch.testing.assert_close(
        control_gradient,
        original + 3 * (record["MSE_gradient_scale"] - 1) * vectors["full"],
    )
    torch.testing.assert_close(
        (record["MSE_gradient_scale"] * vectors["full"]).norm(),
        (vectors["mean"] + vectors["angular"]).norm(),
    )


def test_optimizer_forks_do_not_share_moments() -> None:
    """A deep state copy reproduces an AdamW update without modifying the anchor moments."""
    torch.manual_seed(15)
    parameter = torch.nn.Parameter(torch.randn(9, dtype=torch.float64))
    optimizer = torch.optim.AdamW([parameter], lr=0.0002, weight_decay=0.001)
    parameter.square().mean().backward()
    optimizer.step()
    anchor_value = parameter.detach().clone()
    anchor_state = copy.deepcopy(optimizer.state_dict())
    untouched = copy.deepcopy(anchor_state)
    outputs = []
    for _ in range(2):
        new = torch.nn.Parameter(anchor_value.clone())
        fork = torch.optim.AdamW([new], lr=0.0002, weight_decay=0.001)
        fork.load_state_dict(copy.deepcopy(anchor_state))
        new.square().mean().backward()
        fork.step()
        outputs.append(new.detach().clone())
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    for key, value in anchor_state["state"][0].items():
        torch.testing.assert_close(value, untouched["state"][0][key], atol=0, rtol=0)
