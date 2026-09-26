"""Counterexamples for source semantics, loss gradients and diagnostic isolation."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor

from rico.domain.hopfield.model import HopfieldEncoder
from rico.research.response_objective.objectives import (
    LossWeights,
    donor_reference,
    loss_terms,
    weighted_loss,
)
from rico.research.response_objective.study import forward_trace, key_projection
from rico.research.response_objective.tracing import derivative_ledger, graph_record


def fixture_data() -> dict[str, Any]:
    """Build aligned small effect and donor axes with distinct FIT and TUNE rows."""
    torch.manual_seed(125)
    return {
        "family_fit": torch.randn(5, 64),
        "family_tune": torch.randn(3, 64),
        "coefficient_fit": torch.randn(5, 4),
        "coefficient_tune": torch.randn(3, 4),
        "values": torch.randn(5, 7),
        "matched_fit": torch.randn(5, 7),
        "matched_tune": torch.randn(3, 7),
        "truth_fit": torch.randn(5, 7),
        "truth_tune": torch.randn(3, 7),
        "shift_fit": torch.randn(5, 7),
        "shift_tune": torch.randn(3, 7),
    }


def test_weight_schema_and_unknown_terms() -> None:
    """Every weight has a semantic description and unregistered loss names fail."""
    fields = LossWeights.model_json_schema()["properties"]
    assert all(value["description"] for value in fields.values())
    with pytest.raises(ValueError):
        LossWeights.model_validate({"response": 1})


def test_self_mask_before_adaptive_temperature() -> None:
    """Arbitrarily large diagonal similarities cannot affect FIT probabilities."""
    data = fixture_data()
    a = torch.randn(5, 5, requires_grad=True)
    b = a.detach().clone().requires_grad_(True)
    with torch.no_grad():
        b.fill_diagonal_(1000)
    target = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    assert torch.count_nonzero(target.diag()) == 0
    policy = {"topk": 5, "regime": "adaptive_moderate"}
    left, nodes1, _ = loss_terms(a, target, data, "fit", policy)
    right, nodes2, _ = loss_terms(b, target, data, "fit", policy)
    for name in left:
        torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)
    assert torch.count_nonzero(nodes1["probability"].diag()) == 0
    torch.testing.assert_close(
        nodes1["deployment_probability"],
        nodes2["deployment_probability"],
        rtol=0,
        atol=0,
    )
    gradient = torch.autograd.grad(left["donor_kl"], a)[0]
    assert torch.count_nonzero(gradient.diag()) == 0


def test_loss_sum_gradient_identity_and_gradcheck() -> None:
    """The total gradient is the weighted sum; smooth KL agrees with finite differences."""
    data = {
        k: v.double() if isinstance(v, Tensor) else v for k, v in fixture_data().items()
    }
    sim = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    reference = donor_reference(
        data["coefficient_tune"], data["coefficient_fit"], False
    )
    policy = {"topk": 5, "regime": "fixed_040"}
    terms, _, _ = loss_terms(sim, reference, data, "tune", policy)
    weights = LossWeights(
        donor_kl=0.3, coefficient_mse=0.2, matched_gene_mse=0.1, global_correlation=0.4
    )
    gradients = [
        torch.autograd.grad(value, sim, retain_graph=True)[0] * getattr(weights, name)
        for name, value in terms.items()
    ]
    actual = torch.autograd.grad(weighted_loss(terms, weights), sim)[0]
    torch.testing.assert_close(
        actual, torch.stack(gradients).sum(0), rtol=1e-10, atol=1e-10
    )

    def objective(value: Tensor) -> Tensor:
        """Expose a smooth off-diagonal-free KL function for numerical differentiation."""
        return loss_terms(value, reference, data, "tune", policy)[0]["donor_kl"]

    assert torch.autograd.gradcheck(objective, (sim,), atol=1e-5, rtol=1e-3)


def test_observer_is_non_mutating() -> None:
    """Diagnostics leave gradients, RNG and eight AdamW updates bitwise unchanged."""
    data = fixture_data()
    model = HopfieldEncoder(192, 16, 8)
    original = copy.deepcopy(model)
    key = torch.randn(5, 64)
    reference = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    optimizers = [
        torch.optim.AdamW(item.parameters(), lr=0.0002) for item in (model, original)
    ]
    policy = {"topk": 5, "regime": "fixed_040"}
    for _ in range(8):
        for index, (item, optimizer) in enumerate(zip((model, original), optimizers)):
            optimizer.zero_grad(set_to_none=True)
            sim, nodes = forward_trace(item, data, key, "fit")
            terms, boundaries, _ = loss_terms(sim, reference, data, "fit", policy)
            nodes.update(boundaries)
            rng = torch.get_rng_state().clone()
            if index == 0:
                ledger, _ = derivative_ledger(terms, nodes, LossWeights())
                assert (
                    ledger["terms"]["donor_kl"]["derivatives"][
                        "predicted_global_delta"
                    ]["status"]
                    == "disconnected"
                )
                assert all(p.grad is None for p in item.parameters())
                assert torch.equal(rng, torch.get_rng_state())
            weighted_loss(terms, LossWeights()).backward()
            optimizer.step()
        for left, right in zip(model.parameters(), original.parameters()):
            assert torch.equal(left, right)


def test_graph_contains_parameters_and_both_paths() -> None:
    """The DAG records query and donor input paths plus every parameter leaf."""
    data = fixture_data()
    model = HopfieldEncoder(192, 16, 8)
    sim, nodes = forward_trace(model, data, torch.randn(5, 64), "tune")
    target = donor_reference(data["coefficient_tune"], data["coefficient_fit"], False)
    terms, boundaries, _ = loss_terms(
        sim, target, data, "tune", {"topk": 5, "regime": "fixed_040"}
    )
    nodes.update(boundaries)
    graph = graph_record(terms, nodes)
    leaves = {name for node in graph["nodes"] for name in node["leaf_names"]}
    assert {"query_input", "key_input"} <= leaves
    assert {"parameter." + name for name, _ in model.named_parameters()} <= leaves
    assert len(graph["nodes"]) > 20


def test_projection_is_fit_defined_and_semantics_distinct() -> None:
    """Different biological source arrays do not silently reuse one projection."""
    rng = np.random.default_rng(51)
    control = rng.normal(size=(70, 68)).astype(np.float32)
    observed = rng.normal(size=(70, 68)).astype(np.float32)
    a, ta = key_projection(control)
    b, tb = key_projection(observed)
    np.testing.assert_allclose(a.std(0), 0.2, rtol=1e-5)
    assert not np.array_equal(a, b)
    assert not np.array_equal(ta["basis"], tb["basis"])
    with pytest.raises(ValueError):
        key_projection(observed[:10])


def test_decoded_geometry_is_basis_covariant() -> None:
    """Gene error is a decoder-Gram quadratic form, not arbitrary coefficient MSE."""
    torch.manual_seed(912)
    b = torch.randn(7, 4, dtype=torch.float64)
    e = torch.randn(3, 4, dtype=torch.float64)
    g = b.T @ b
    lhs = (e @ b.T).square().sum(1)
    rhs = ((e @ g) * e).sum(1)
    torch.testing.assert_close(lhs, rhs)
    assert not torch.allclose(lhs, e.square().sum(1))
    rotation = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64))[0]
    torch.testing.assert_close(e @ b.T, (e @ rotation) @ (b @ rotation).T)


def test_hold_cannot_be_a_training_split() -> None:
    """HOLD truth cannot enter the loss factory even with fabricated input fields."""
    with pytest.raises(ValueError, match="never HOLD"):
        loss_terms(torch.randn(3, 5), torch.ones(3, 5) / 5, fixture_data(), "hold", {})


def test_teacher_temperature_ignores_tune_labels() -> None:
    """TUNE changes cannot alter a FIT-derived teacher temperature or FIT targets."""
    from rico.research.response_objective.teacher_geometry import teacher

    data = fixture_data()
    data["decoder"] = torch.randn(7, 4)
    changed = copy.deepcopy(data)
    changed["coefficient_tune"] = torch.randn(3, 4) * 100
    changed["matched_tune"] = torch.randn(3, 7) * 100
    for kind in ("decoded_effect_pearson", "measured_effect_pearson"):
        reference, contract = teacher(data, kind, 0.8)
        other, modified = teacher(changed, kind, 0.8)
        assert contract["temperature"] == modified["temperature"]
        assert abs(contract["actual_FIT_entropy"] - 0.8) < 1e-5
        assert torch.equal(reference["fit"], other["fit"])
        assert not torch.equal(reference["tune"], other["tune"])
        assert not reference["fit"].requires_grad
        assert torch.count_nonzero(reference["fit"].diag()) == 0


def test_teacher_reference_preserves_original_coefficients() -> None:
    """The Stage 2 baseline is exactly the same detached teacher as Stage 1."""
    from rico.research.response_objective.teacher_geometry import teacher

    data = fixture_data()
    reference, contract = teacher(data, "coefficient_pearson", 0.8)
    for split in ("fit", "tune"):
        original = donor_reference(
            data["coefficient_" + split], data["coefficient_fit"], split == "fit"
        )
        assert torch.equal(original, reference[split])
    assert contract["temperature"] == 0.043
    with pytest.raises(ValueError, match="Unregistered"):
        teacher(data, "control_target", 0.8)


def test_ridge_crossfit_excludes_own_response() -> None:
    """Deleting a response prevents it from affecting its own LOO or fold prediction."""
    from rico.research.response_objective.crossfit import crossfit_predictions

    torch.manual_seed(76)
    x, y = torch.randn(15, 7).double(), torch.randn(15, 4).double()
    penalty = torch.linspace(0.5, 3, 7).double()
    old = crossfit_predictions(x, y, penalty)
    altered = y.clone()
    altered[3] += 10
    new = crossfit_predictions(x, altered, penalty)
    assert not torch.allclose(old["fitted"][3], new["fitted"][3])
    torch.testing.assert_close(old["loo"][3], new["loo"][3], atol=1e-10, rtol=1e-10)
    fold = old["folds"] == old["folds"][3]
    held = int(old["folds"][3])
    torch.testing.assert_close(
        old["fold_predictions"][held], new["fold_predictions"][held], atol=0, rtol=0
    )
    torch.testing.assert_close(
        old["fivefold"][fold], new["fivefold"][fold], atol=0, rtol=0
    )
    assert float(old["deletion_errors"].max()) < 1e-9


def test_query_feature_override_preserves_donors() -> None:
    """A FIT query intervention cannot change the donor input or unseen query rows."""
    from rico.research.response_objective.study import feature_arm

    data = fixture_data()
    data["query_family_by_arm"] = {"test": data["family_fit"] + 1}
    altered = feature_arm(data, "test")
    assert altered["family_fit"] is data["family_fit"]
    assert "query_family_fit" not in data
    model = HopfieldEncoder(192, 16, 8)
    key = torch.randn(5, 64)
    _, original = forward_trace(model, data, key, "fit")
    _, changed = forward_trace(model, altered, key, "fit")
    assert torch.equal(original["key_input"], changed["key_input"])
    assert not torch.equal(original["query_input"], changed["query_input"])
    _, original = forward_trace(model, data, key, "tune")
    _, changed = forward_trace(model, altered, key, "tune")
    assert torch.equal(original["query_input"], changed["query_input"])
    assert torch.equal(original["key_input"], changed["key_input"])


def test_composite_observer_matches_actual_backward() -> None:
    """The ledger's weighted parameter gradient equals the multi-term backward pass."""
    from rico.research.response_objective.study import observe

    data = {
        name: value.double() if isinstance(value, Tensor) else value
        for name, value in fixture_data().items()
    }
    model = HopfieldEncoder(192, 16, 8).double()
    reference = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    weights = LossWeights(donor_kl=1.0, matched_gene_mse=2.3)
    total, record, expected, _, kl_gradient = observe(
        model,
        data,
        torch.randn(5, 64, dtype=torch.float64),
        "fit",
        reference,
        {"topk": 5, "regime": "fixed_040"},
        None,
        weights,
    )
    assert all(parameter.grad is None for parameter in model.parameters())
    total.backward()
    gradients = [
        parameter.grad.flatten()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    actual = torch.cat(gradients)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    assert not torch.equal(expected, kl_gradient)
    assert record["terms"]["matched_gene_mse"]["weight"] == 2.3
    assert record["gradient_accounting"]["relative_additivity_error"] < 1e-10


def test_gradient_accounting_rejects_missing_active_term(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ledger that omits the active MSE derivative is rejected before optimization."""
    from rico.research.response_objective import study

    original = study.derivative_ledger

    def incomplete(
        terms: dict[str, Tensor], named: dict[str, Tensor], weights: LossWeights
    ) -> tuple[dict[str, Any], dict[str, Tensor]]:
        """Construct a deliberately incorrect derivative report for the counterexample."""
        record, vectors = original(terms, named, weights)
        vectors["matched_gene_mse"] = torch.zeros_like(vectors["matched_gene_mse"])
        return record, vectors

    monkeypatch.setattr(study, "derivative_ledger", incomplete)
    data = fixture_data()
    model = HopfieldEncoder(192, 16, 8)
    reference = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    with pytest.raises(ValueError, match="disagree"):
        study.observe(
            model,
            data,
            torch.randn(5, 64),
            "fit",
            reference,
            {"topk": 5, "regime": "fixed_040"},
            None,
            LossWeights(matched_gene_mse=2.3),
        )


def test_fold_similarity_matches_explicit_rows_and_gradients() -> None:
    """Fold-conditioned donor scores and gradients equal an explicit per-query loop."""
    from rico.research.response_objective.study import fold_similarity

    torch.manual_seed(311)
    query = torch.randn(7, 4, dtype=torch.float64, requires_grad=True)
    keys = torch.randn(21, 4, dtype=torch.float64, requires_grad=True)
    assignment = torch.arange(7) % 3
    actual = fold_similarity(query, keys, assignment)
    banks = keys.reshape(3, 7, 4)
    expected = torch.stack([query[i] @ banks[assignment[i]].T for i in range(7)])
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    probe = torch.randn_like(actual)
    left = torch.autograd.grad((actual * probe).sum(), (query, keys), retain_graph=True)
    right = torch.autograd.grad((expected * probe).sum(), (query, keys))
    for a, b in zip(left, right):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


def test_fold_donor_routing_only_changes_training_keys() -> None:
    """Fold-specific donor features never replace the inference donor bank."""
    from rico.research.response_objective.study import feature_arm

    data = fixture_data()
    data["query_family_by_arm"] = {
        "both": data["family_fit"],
        "baseline": data["family_fit"],
    }
    data["fold_donor_by_arm"] = {"both": torch.randn(2, 5, 64)}
    data["query_fold_assignment"] = torch.arange(5) % 2
    altered = feature_arm(data, "both")
    assert "fold_donor_family" not in feature_arm(altered, "baseline")
    model, key = HopfieldEncoder(192, 16, 8), torch.randn(5, 64)
    _, fit_nodes = forward_trace(model, altered, key, "fit")
    assert fit_nodes["key_input"].shape == (10, 192)
    original, _ = forward_trace(model, data, key, "tune")
    changed, tune_nodes = forward_trace(model, altered, key, "tune")
    assert tune_nodes["key_input"].shape == (5, 192)
    torch.testing.assert_close(original, changed, rtol=0, atol=0)
