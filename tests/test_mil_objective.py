"""CPU checks against the pre-extraction loss equations, including gradients."""

from dataclasses import fields, replace
from typing import cast

import pytest
import torch
from torch.nn import functional as F

from rico.domain.mil.settings import PredictorLoss
from rico.loss.mil.objective import ObjectiveInputs, compute_objective
from rico.metrics.correlation import mil_row_correlation
from rico.metrics.mil.measurements import (
    MILObjectiveConfig,
    mil_objective,
    recompute_mil_objective,
)


def fixed_target_varpro(
    query: torch.Tensor, target: torch.Tensor, differentiable: bool = False
) -> torch.Tensor:
    """Original ridge VarPro with regularization normalized by target dimension."""
    q, t = query.double(), target.double()
    qm, tm = q.mean(0), t.mean(0)
    x, y = q - qm, t - tm
    normal = x.T @ x / len(x) + 0.01 * torch.eye(
        q.shape[1], device=q.device, dtype=q.dtype
    )
    if differentiable:
        w = torch.linalg.solve(normal, x.T @ y / len(x))
        b = tm - qm @ w
    else:
        with torch.no_grad():
            w = torch.linalg.solve(normal, x.T @ y / len(x))
            b = tm - qm @ w
    return (
        torch.nn.functional.mse_loss(q @ w + b, t)
        + 0.01 * w.square().sum() / t.shape[1]
    )


def inputs(dtype: torch.dtype) -> ObjectiveInputs:
    g = torch.Generator().manual_seed(918)

    def rand(*shape: int, grad: bool = False) -> torch.Tensor:
        return torch.randn(*shape, generator=g, dtype=dtype).requires_grad_(grad)

    return ObjectiveInputs(
        coefficients=rand(3, 2, grad=True),
        response_basis=rand(5, 2, grad=True),
        matched_response=rand(3, 5),
        gene_prediction=rand(3, 5, grad=True),
        gene_target=rand(3, 5),
        reliability=torch.tensor([0.2, 1.0, 1.8], dtype=dtype),
        gene_mse_scale=torch.tensor(0.7, dtype=dtype),
        query=rand(3, 4, grad=True),
        teacher_keys=rand(3, 4, grad=True),
        retrieval_matrix=rand(6, 6, grad=True),
        full_queries=rand(7, 4, grad=True),
        reconstruction_target=rand(7, 5),
    )


def preceding_objective(
    x: ObjectiveInputs,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    # Frozen equations from training.py at 184f29d. Keep this independent of
    # compute_objective so changed weights, reductions, or terms fail the test.
    error = (x.coefficients @ x.response_basis.T - x.matched_response).square().mean(1)
    parts = dict(
        coefficient=0.1 * (x.reliability * error * x.gene_mse_scale).mean(),
        gene_correlation=x.coefficients.sum() * 0.0,
    )
    parts["metric_regularization"] = (
        0.1
        * (
            x.retrieval_matrix.T @ x.retrieval_matrix
            - torch.eye(6, dtype=x.query.dtype)
        )
        .square()
        .sum()
        / 6
    )
    parts["alignment"] = (
        x.reliability
        * (1 - F.cosine_similarity(x.query, x.teacher_keys.detach(), dim=1))
    ).mean()
    parts["reconstruction"] = 0.1 * fixed_target_varpro(
        x.full_queries, x.reconstruction_target
    )
    total = sum(parts.values())
    loss = (
        0.2
        * (
            x.reliability * (1 - mil_row_correlation(x.gene_prediction, x.gene_target))
        ).mean()
    )
    total = total - parts["gene_correlation"] + loss
    parts["gene_correlation"] = loss
    return total, parts


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_values_components_and_gradients_match_preceding_objective(
    dtype: torch.dtype,
) -> None:
    x = inputs(dtype)
    result = compute_objective(x)
    reference, parts = preceding_objective(x)
    torch.testing.assert_close(result.total, reference, rtol=0, atol=0)
    for name in parts:
        torch.testing.assert_close(result.terms[name], parts[name], rtol=0, atol=0)
    parameters = [
        getattr(x, f.name) for f in fields(x) if getattr(x, f.name).requires_grad
    ]
    actual = torch.autograd.grad(
        result.total, parameters, retain_graph=True, allow_unused=True
    )
    expected = torch.autograd.grad(reference, parameters, allow_unused=True)
    for a, b in zip(actual, expected, strict=True):
        if b is None:
            assert a is None
        else:
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_metric_recomputes_without_changing_inputs_gradients_or_rng():
    x = inputs(torch.float32)
    before = {f.name: getattr(x, f.name).detach().clone() for f in fields(x)}
    state = torch.get_rng_state().clone()
    total = compute_objective(x).total
    assert mil_objective(**vars(x)) == float(total.detach())
    assert torch.equal(state, torch.get_rng_state())
    for f in fields(x):
        value = getattr(x, f.name)
        assert value.grad is None
        assert torch.equal(value, before[f.name])
    total.backward()  # Measurement must leave the training graph usable.
    assert x.query.grad is not None and x.teacher_keys.grad is None


@pytest.mark.parametrize(
    "field",
    ["coefficients", "gene_prediction", "query", "retrieval_matrix", "full_queries"],
)
def test_metric_responds_to_each_loss_path(field: str) -> None:
    x = inputs(torch.float64)
    baseline = mil_objective(**vars(x))
    perturbation = torch.zeros_like(getattr(x, field))
    perturbation.reshape(-1)[0] = 0.17
    changed = replace(x, **{field: getattr(x, field) + perturbation})
    assert mil_objective(**vars(changed)) != baseline


def test_rejects_scalar_terms_nonfinite_values_and_broadcasting_errors():
    with pytest.raises(TypeError, match="tensor-level"):
        recompute_mil_objective(
            cast(ObjectiveInputs, {"coefficient": 0.1}),
        )
    x = inputs(torch.float32)
    with pytest.raises(ValueError, match="Nonfinite"):
        recompute_mil_objective(
            replace(x, gene_prediction=x.gene_prediction * float("nan")),
        )
    with pytest.raises(ValueError, match="reliability"):
        compute_objective(replace(x, reliability=x.reliability[:, None]))


def test_metric_tensor_mapping_crosses_isolated_module_boundary():
    # VIPER loads stage and metric modules separately; class identity is local.
    x = inputs(torch.float32)
    payload = {field.name: getattr(x, field.name).detach() for field in fields(x)}
    before = {name: value.clone() for name, value in payload.items()}
    assert recompute_mil_objective(payload) == float(
        compute_objective(x).total.detach()
    )
    for name, value in payload.items():
        assert torch.equal(value, before[name]) and value.grad is None
    empty: dict[str, torch.Tensor] = {}
    for bad in (
        empty,
        dict(payload, extra=torch.tensor(0.0)),
        dict(payload, coefficients=0.1),
    ):
        with pytest.raises(TypeError, match="tensor-level"):
            recompute_mil_objective(cast(ObjectiveInputs, bad))


def test_custom_loss_weights_and_ridge_apply_to_metric_recomputation() -> None:
    batch = inputs(torch.float64)
    settings = PredictorLoss(coefficient=0.0, reconstruction_ridge=0.3)
    result = compute_objective(batch, settings)
    assert result.terms["coefficient"].item() == 0.0
    assert (
        result.terms["reconstruction"].item()
        != compute_objective(batch).terms["reconstruction"].item()
    )
    config = MILObjectiveConfig(loss=settings)
    assert mil_objective(**vars(batch), config=config) == float(result.total.detach())
