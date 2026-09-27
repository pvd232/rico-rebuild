"""Verify search controls preserve baseline arithmetic and block malformed trials."""

import copy

import pytest
import torch

from rico.domain.asymmetric_calibrated import calibrated_weights as legacy_weights
from rico.research.response_objective.objectives import LossWeights
from rico.research.response_objective.retrieval import calibrated_weights
from rico.research.response_objective.training_settings import (
    TrainingSettings,
    scheduled_weights,
)
from rico.research.response_objective.validation_search import (
    Candidate,
    bind,
    validate_config,
)


def test_legacy_readout_exact():
    """The configurable readout must not perturb any existing policy's arithmetic."""
    torch.manual_seed(71)
    scores = torch.randn(4, 12)
    for regime in (
        "adaptive_current",
        "adaptive_moderate",
        "fixed_040",
        "fixed_055",
        "fixed_070",
    ):
        policy = {"topk": 7, "regime": regime}
        assert torch.equal(
            calibrated_weights(scores, policy), legacy_weights(scores, policy)
        )


def test_explicit_policy_and_gradients():
    """Full-support fixed policy equals ordinary softmax and retains score gradients."""
    s = torch.randn(3, 7, requires_grad=True)
    weights = calibrated_weights(s, {"topk": 7, "temperature": 0.07})
    torch.testing.assert_close(weights, (s / 0.07).softmax(1))
    assert torch.isfinite(
        torch.autograd.grad((weights * torch.arange(7)).sum(), s)[0]
    ).all()
    with pytest.raises(ValueError):
        calibrated_weights(s, {"topk": 7, "temperature": 0})


def test_binding_never_changes_source_values():
    """Scaling a donor key cannot mutate the parent descriptor or donor bank."""
    data = {
        "keys": {"observed_effect_svd64": torch.ones(2, 64)},
        "values": torch.ones(2, 10),
    }
    saved = copy.deepcopy(data)
    candidate = Candidate(name="scaled", key_scale=2)
    local = bind(data, candidate)
    assert torch.equal(
        data["keys"]["observed_effect_svd64"], saved["keys"]["observed_effect_svd64"]
    )
    assert torch.equal(local["keys"]["observed_effect_svd64"], torch.full((2, 64), 2.0))
    assert local["values"] is data["values"]


def test_settings_defaults_and_warmup():
    """Default settings retain the accepted update and warmup affects only MSE."""
    cfg = TrainingSettings()
    assert (
        cfg.epochs,
        cfg.learning_rate,
        cfg.weight_decay,
        cfg.training_temperature,
    ) == (180, 0.0002, 0.001, 0.041)
    weights = LossWeights(matched_gene_mse=100, global_correlation=3)
    assert scheduled_weights(weights, cfg, 0) is weights
    warmed = scheduled_weights(weights, TrainingSettings(mse_warmup_updates=30), 15)
    assert (
        warmed.matched_gene_mse == 50
        and warmed.global_correlation == 3
        and warmed.donor_kl == 1
    )


def test_search_config_is_bounded_and_named():
    """Reject repeated or absent controls and undeclared hyperparameters."""
    validate_config(
        {"candidates": [{"name": "control"}, {"name": "mse", "mse_ratio": 0.1}]}
    )
    for candidates in (
        [{"name": "not_control"}],
        [{"name": "control"}, {"name": "control"}],
        [{"name": "control", "mse_ratio": -1}],
    ):
        with pytest.raises(ValueError):
            validate_config({"candidates": candidates})
    with pytest.raises(ValueError):
        Candidate.model_validate({"name": "bad", "settings": {"learning_rate": -1}})


def test_query_weighting_retains_donors_and_uses_fit_truth_only():
    """Response-strength weighting acts on TRAIN queries, never donor inclusion."""
    data = {
        "keys": {"observed_effect_svd64": torch.ones(3, 64)},
        "values": torch.ones(3, 10),
        "truth_fit": torch.tensor([[1.0, 0.0], [2.0, 0.0], [4.0, 0.0]]),
    }
    local = bind(data, Candidate(name="weighted", query_weight_power=1))
    expected = torch.tensor([1.0, 2.0, 4.0]) / (7 / 3)
    torch.testing.assert_close(local["row_loss_weights_fit"], expected)
    assert local["values"] is data["values"]
    assert "row_loss_weights_fit" not in data and "row_loss_weights_tune" not in local


def test_weighted_objective_keeps_unweighted_reporting():
    """Manual weighted row KL agrees and reported PD remains ordinary macro PD."""
    from rico.research.response_objective.objectives import loss_terms, row_correlation

    torch.manual_seed(3)
    s = torch.randn(3, 3, requires_grad=True)
    ref = torch.ones(3, 3) - torch.eye(3)
    ref /= 2
    data = {
        "coefficient_fit": torch.randn(3, 2),
        "values": torch.randn(3, 7),
        "matched_fit": torch.randn(3, 7),
        "shift_fit": torch.randn(3, 7),
        "truth_fit": torch.randn(3, 7),
        "row_loss_weights_fit": torch.tensor([0.5, 1.0, 1.5]),
    }
    terms, nodes, metrics = loss_terms(
        s, ref, data, "fit", {"topk": 3, "regime": "fixed_040"}
    )
    expected = (
        torch.nn.functional.kl_div(nodes["log_probability"], ref, reduction="none").sum(
            1
        )
        * data["row_loss_weights_fit"]
    ).mean()
    torch.testing.assert_close(terms["donor_kl"], expected)
    torch.testing.assert_close(
        metrics["training_global_PD"],
        row_correlation(nodes["predicted_global_delta"], data["truth_fit"]).mean(),
    )
    assert torch.isfinite(torch.autograd.grad(terms["donor_kl"], s)[0]).all()
