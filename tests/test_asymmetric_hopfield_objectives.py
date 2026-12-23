"""Objective equations, rejected inputs, and the FIT-to-metric training boundary."""

from __future__ import annotations

import math
from typing import Literal

import pytest
import torch
from pydantic import ValidationError
from torch import Tensor
from torch.nn import functional as F

from rico.domain.hopfield.asymmetric.teacher import donor_reference
from rico.domain.hopfield.asymmetric.training import (
    calibrate_loss,
    fit_encoder,
    similarity,
)
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.loss.hopfield.objective import (
    LossWeights,
    loss_terms,
    weighted_loss,
)
from rico.metrics.correlation import row_correlation
from rico.metrics.hopfield.measurements import hopfield_objective
from rico.stages.hopfield.config import HopfieldCalibrationConfig, HopfieldTrainConfig


def objective_inputs(
    dtype: torch.dtype = torch.float64, seed: int = 123457
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Supply nonuniform donor distributions and distinct query targets."""
    generator = torch.Generator().manual_seed(seed)
    sim = torch.randn(4, 4, generator=generator, dtype=dtype).requires_grad_()
    teacher = torch.rand(4, 4, generator=generator, dtype=dtype)
    teacher.fill_diagonal_(0)
    teacher /= teacher.sum(1, keepdim=True)
    values = torch.randn(4, 5, generator=generator, dtype=dtype)
    target = torch.randn(4, 5, generator=generator, dtype=dtype)
    return sim, teacher, values, target


@pytest.mark.parametrize("seed", [123457, 123458, 123459])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_loss_and_gradient_match_independent_equations(
    dtype: torch.dtype, seed: int
) -> None:
    """Check scalar reductions and an analytic softmax gradient for both terms."""
    sim, teacher, values, target = objective_inputs(dtype, seed)
    temperature = 0.075
    weights = LossWeights(matched_gene_mse=0.2)
    terms = loss_terms(sim, teacher, values, target, temperature)
    loss = weighted_loss(terms, weights)
    gradient = torch.autograd.grad(loss, sim)[0]
    with torch.no_grad():
        logits = sim / temperature
        logits.fill_diagonal_(-1e9 / temperature)
        log_p = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        p = log_p.exp()
        n, g = values.shape
        kl = (torch.special.xlogy(teacher, teacher) - teacher * log_p).sum() / n
        error = p @ values - target
        mse = error.square().sum() / (n * g)
        response_derivative = 2 * error @ values.T / (n * g)
        expected_gradient = (p - teacher) / (n * temperature)
        expected_gradient += (
            weights.matched_gene_mse
            * p
            * (response_derivative - (response_derivative * p).sum(1, keepdim=True))
            / temperature
        )
        expected_gradient.fill_diagonal_(0)
    assert set(terms) == {"donor_kl", "matched_gene_mse"}
    torch.testing.assert_close(terms["donor_kl"], kl, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(terms["matched_gene_mse"], mse)
    torch.testing.assert_close(loss, kl + 0.2 * mse, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(gradient, expected_gradient, rtol=2e-5, atol=2e-6)
    assert torch.count_nonzero(gradient.diagonal()) == 0


def test_two_fit_rows_cannot_retrieve_themselves() -> None:
    """Each of two FIT rows must predict exclusively from the other donor."""
    sim = torch.tensor([[100.0, -100.0], [-100.0, 100.0]], requires_grad=True)
    teacher = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    values = torch.tensor([[1.0, 2.0], [4.0, 6.0]])
    terms = loss_terms(sim, teacher, values, values.flip(0), 0.075)
    assert all(float(term.detach()) == 0 for term in terms.values())


@pytest.mark.parametrize("field", ["similarity", "reference", "values", "target"])
def test_misaligned_axes_are_rejected(
    field: Literal["similarity", "reference", "values", "target"],
) -> None:
    """Reject row slices that PyTorch would otherwise broadcast or multiply."""
    inputs = dict(
        zip(("similarity", "reference", "values", "target"), objective_inputs())
    )
    inputs[field] = inputs[field][:1]
    with pytest.raises(ValueError, match="square|axes|aligned"):
        loss_terms(**inputs, temperature=0.075)


@pytest.mark.parametrize("temperature", [0, -1, 3, math.inf, math.nan, 1e-320])
def test_invalid_or_numerically_unusable_temperature_is_rejected(
    temperature: float,
) -> None:
    """Reject invalid temperatures before they can produce a NaN objective."""
    with pytest.raises(ValueError, match="temperature"):
        loss_terms(*objective_inputs(), temperature)


@pytest.mark.parametrize(
    "defect", ["negative", "self", "mass", "nonfinite", "gradient"]
)
def test_invalid_teacher_is_rejected(defect: str) -> None:
    """A fixed teacher has finite nonnegative rows summing to one and no self mass."""
    sim, teacher, values, target = objective_inputs()
    if defect == "negative":
        teacher[0, 1] = -0.1
    elif defect == "self":
        teacher[0, 0] = 0.1
    elif defect == "mass":
        teacher *= 2
    elif defect == "nonfinite":
        teacher[0, 1] = math.nan
    else:
        teacher.requires_grad_()
    with pytest.raises(ValueError, match="fixed|finite|normalized"):
        loss_terms(sim, teacher, values, target, 0.075)


@pytest.mark.parametrize("defect", ["dtype", "nonfinite", "gradient"])
def test_invalid_response_inputs_are_rejected(defect: str) -> None:
    """Responses must be finite fixed matrices with the similarity dtype."""
    sim, teacher, values, target = objective_inputs()
    if defect == "dtype":
        values = values.float()
    elif defect == "nonfinite":
        target[0, 0] = math.inf
    else:
        values.requires_grad_()
    with pytest.raises(ValueError, match="dtype|finite|fixed"):
        loss_terms(sim, teacher, values, target, 0.075)


@pytest.mark.parametrize("field", ["donor_kl", "matched_gene_mse"])
@pytest.mark.parametrize("weight", [-1, math.inf, math.nan])
def test_weights_require_nonnegative_finite_terms(field: str, weight: float) -> None:
    """Reject negative and nonfinite coefficients."""
    coefficients = {"donor_kl": 1.0, "matched_gene_mse": 0.2}
    coefficients[field] = weight
    with pytest.raises(ValidationError):
        LossWeights.model_validate(coefficients)


def test_objective_ablation_weights_and_gradients() -> None:
    """Check the update for each arm, including the unchanged default."""
    norms = {"donor_kl": 2.0, "matched_gene_mse": 1.0}
    for objective, kl, mse in (
        ("calibrated", 1.0, 0.2),
        ("kl_only", 1.0, 0.0),
        ("mse_only", 0.0, 1.0),
        ("equal_gradient", 1.0, 2.0),
    ):
        config = HopfieldTrainConfig.model_validate({"objective": objective})
        weights = LossWeights.from_norms(
            norms, config.mse_gradient_ratio, config.objective
        )
        sim, teacher, values, target = objective_inputs()
        terms = loss_terms(sim, teacher, values, target, 0.075)
        actual = weighted_loss(terms, weights)
        expected = kl * terms["donor_kl"] + mse * terms["matched_gene_mse"]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, sim, retain_graph=True)[0],
            torch.autograd.grad(expected, sim)[0],
        )
    assert LossWeights.from_norms(norms, 0.3, "equal_gradient").matched_gene_mse == 2.0
    assert LossWeights.from_norms(norms, 0.3).matched_gene_mse == 0.6
    with pytest.raises(ValidationError):
        LossWeights(donor_kl=0.0, matched_gene_mse=0.0)
    with pytest.raises(ValueError):
        LossWeights.from_norms(dict(norms, matched_gene_mse=0.0), 0.1)


def test_removed_loss_fields_are_rejected_and_schema_is_documented() -> None:
    """New calibration records contain exactly the two described active terms."""
    with pytest.raises(ValidationError, match="coefficient_mse"):
        LossWeights.model_validate({"matched_gene_mse": 0.2, "coefficient_mse": 0.0})
    properties = LossWeights.model_json_schema()["properties"]
    assert set(properties) == {"donor_kl", "matched_gene_mse"}
    assert all(field["description"] for field in properties.values())


def test_coordinate_teacher_preserves_original_sorted_softmax() -> None:
    """Keep the entropy-calibration teacher byte-identical for supported dtypes."""
    for dtype in (torch.float32, torch.float64):
        coordinates = objective_inputs(dtype)[2].requires_grad_()
        centered = F.normalize(coordinates - coordinates.mean(1, keepdim=True), dim=1)
        logits = centered @ centered.T / 0.043
        logits.fill_diagonal_(-1e9)
        top = torch.topk(logits, k=len(coordinates) - 1, dim=1)
        expected = torch.zeros_like(logits).scatter(
            1, top.indices, top.values.softmax(1)
        )
        actual = donor_reference(coordinates)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not actual.requires_grad


def test_row_correlation_rejects_broadcast_and_preserves_constant_rows() -> None:
    """Selection accepts aligned rows and assigns zero to constant profiles."""
    left = torch.tensor([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0]])
    torch.testing.assert_close(row_correlation(left, left), torch.tensor([1.0, 0.0]))
    with pytest.raises(ValueError, match="aligned"):
        row_correlation(left, left[:1])


def test_calibration_and_training_use_only_fit_objective_inputs() -> None:
    """Exercise calibration, an optimizer update, checkpoint selection, and metrics."""
    generator = torch.Generator().manual_seed(42)
    data = {
        "family_fit": torch.randn(4, 64, generator=generator),
        "values": torch.randn(4, 5, generator=generator),
        "matched_fit": torch.randn(4, 5, generator=generator),
    }
    key = torch.randn(4, 64, generator=generator)
    reference = objective_inputs(torch.float32)[1]
    queries = {
        "family_tune": torch.randn(2, 64, generator=generator),
        "shift_tune": torch.randn(2, 5, generator=generator),
    }
    truth = torch.randn(2, 5, generator=generator)
    settings = HopfieldCalibrationConfig(hidden_dim=8, latent_dim=4)
    weights, norms = calibrate_loss(data, key, reference, settings)
    assert (
        weights.matched_gene_mse == 0.1 * norms["donor_kl"] / norms["matched_gene_mse"]
    )

    # Independently update the same initialized encoder using the original two equations.
    configure_reproducible_torch(123457, key.device, fast_cuda=False)
    expected = HopfieldEncoder(192, 8, 4)
    optimizer = torch.optim.AdamW(expected.parameters(), lr=0.0002, weight_decay=0.001)
    sim = similarity(expected, data["family_fit"], key)
    masked = sim.masked_fill(torch.eye(4, dtype=torch.bool), -1e9)
    log_p = F.log_softmax(masked / 0.075, dim=1)
    manual_loss = torch.stack(
        (
            F.kl_div(log_p, reference, reduction="batchmean"),
            (log_p.exp() @ data["values"] - data["matched_fit"]).square().mean()
            * weights.matched_gene_mse,
        )
    ).sum()
    manual_loss.backward()
    torch.nn.utils.clip_grad_norm_(expected.parameters(), 5.0)
    optimizer.step()
    recomputed = hopfield_objective(
        sim.detach(),
        reference,
        data["values"],
        data["matched_fit"],
        0.075,
        weights.donor_kl,
        weights.matched_gene_mse,
    )
    assert recomputed == float(manual_loss.detach())
    measurements: list[tuple[int, float]] = []
    selection_scores: list[float] = []

    def log_loss(value: Tensor | float, *, epoch: int, step: int) -> None:
        assert isinstance(value, Tensor) and not value.requires_grad
        assert epoch == step
        measurements.append((epoch, float(value)))

    def log_selection(value: Tensor | float, *, epoch: int, step: int) -> None:
        assert epoch == step == 1
        selection_scores.append(float(value))

    checkpoint, terminal, prediction, history = fit_encoder(
        data,
        key,
        reference,
        weights,
        queries,
        truth,
        HopfieldTrainConfig(epochs=1, hidden_dim=8, latent_dim=4),
        log_loss=log_loss,
        log_selection=log_selection,
    )
    assert selection_scores == [checkpoint["policy"]["tune_PD"]]
    assert [epoch for epoch, _ in measurements] == [0, 1]
    assert measurements[0][1] == float(manual_loss.detach())
    assert set(checkpoint["loss_weights"]) == {"donor_kl", "matched_gene_mse"}
    assert checkpoint["policy"]["epoch"] == 1
    assert terminal["completed_epoch"] == 1
    assert prediction is not None
    assert prediction.shape == truth.shape
    assert len(history) == 1
    for name, parameter in expected.state_dict().items():
        torch.testing.assert_close(
            checkpoint["state_dict"][name], parameter, rtol=0, atol=0
        )
