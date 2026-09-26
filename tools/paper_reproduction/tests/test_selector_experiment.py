"""Counterexamples for selector attribution, prediction averaging and exact resumption."""

import copy
from pathlib import Path

import pytest
import torch

from tools.paper_reproduction.selector_experiment.diagnostics import (
    PRIMARY,
    matrix_report,
    predict,
)
from tools.paper_reproduction.selector_experiment.model import (
    ARMS,
    SelectorModel,
    draw_gumbel,
    pooling_weights,
)
from tools.paper_reproduction.selector_experiment.train import (
    atomic_save,
    choose_confirmation,
    restore_rng,
    rng_state,
    validate_resume,
)
from tools.paper_reproduction.v1_fidelity.model import (
    AdaPertV1,
    ModelConfig,
    categorical_threshold,
)


def fixture_model(arm: str = "hard_gumbel") -> SelectorModel:
    """Make a tiny CPU equation-6 predictor without third-party GAT dependencies."""
    torch.manual_seed(22)
    edge = torch.tensor([[0, 1, 2, 3, 0, 2], [1, 2, 3, 0, 2, 0]])
    semantic = torch.randn(5, 3)
    config = ModelConfig(latent_dim=4, graph_layers=2, hidden_dim=8, dropout=0.2)
    return SelectorModel(edge, 4, semantic, 6, config, arm, 22)


def test_all_arms_share_initial_parameters() -> None:
    """Intervention factors introduce no extra parameters or initialization changes."""
    baseline = fixture_model().state_dict()
    for arm in ARMS:
        current = fixture_model(arm).state_dict()
        for key, expected in baseline.items():
            actual = current[key]
            if expected.is_sparse:
                expected, actual = expected.to_dense(), actual.to_dense()
            assert torch.equal(actual, expected), (arm, key)


def test_binary_parent_forward_parity() -> None:
    """The deterministic binary predictor equals its inherited reconstruction exactly."""
    model = fixture_model("hard_deterministic").eval()
    ids = torch.tensor([0, 1, 4])
    control = torch.randn(3, 6)
    actual, extra = model(control, ids)
    expected, old = AdaPertV1.forward(model, control, ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(extra["context"], old["context"], rtol=0, atol=0)
    assert torch.count_nonzero(extra["context"][-1]) == 0


@pytest.mark.parametrize("mode", ["binary", "weighted"])
def test_support_mass_empty_and_gradients(mode: str) -> None:
    """Weighting cannot introduce nodes, inflate cardinality mass or replace emptiness."""
    scores = torch.tensor([[2.0, 1.0, -3.0], [0.0, 0.0, 0.0]], requires_grad=True)
    gates, counts, prob = categorical_threshold(scores, 1.0, 0.35, False)
    weights = pooling_weights(gates, prob, counts, mode)
    assert torch.equal(weights.detach() > 0, gates.detach() > 0)
    torch.testing.assert_close(weights.sum(-1), counts, rtol=1e-6, atol=1e-6)
    assert torch.count_nonzero(weights[1]) == 0
    (weights * torch.tensor([1.0, 3.0, -2.0])).sum().backward()
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()


def test_probability_information_within_identical_support() -> None:
    """Two identical binary supports may carry different weighted contexts."""
    scores = torch.tensor([[2.0, 1.0, -3.0], [1.0, 2.0, -3.0]])
    gates, counts, prob = categorical_threshold(scores, 1.0, 0.2, False)
    assert torch.equal(gates[0], gates[1])
    nodes = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    binary = pooling_weights(gates, prob, counts, "binary") @ nodes
    weighted = pooling_weights(gates, prob, counts, "weighted") @ nodes
    assert torch.equal(binary[0], binary[1])
    assert not torch.equal(weighted[0], weighted[1])


def test_selector_rng_does_not_advance_dropout_stream() -> None:
    """Removing Gumbel draws cannot alter global Torch/dropout or minibatch RNG."""
    model = fixture_model().train()
    initial = torch.get_rng_state().clone()
    model.components(torch.tensor([0, 1]), model.node_states())
    assert torch.equal(initial, torch.get_rng_state())
    deterministic = fixture_model("hard_deterministic").train()
    torch.manual_seed(301)
    model(torch.randn(3, 6), torch.tensor([0, 1, 2]))
    after_noisy = torch.get_rng_state()
    torch.manual_seed(301)
    deterministic(torch.randn(3, 6), torch.tensor([0, 1, 2]))
    assert torch.equal(after_noisy, torch.get_rng_state())


def test_common_noise_does_not_fabricate_query_information() -> None:
    """Identical scores remain identical masks when the same Gumbel draw is shared."""
    scores = torch.zeros(5, 11)
    generator = torch.Generator().manual_seed(45)
    noise = draw_gumbel((1, 11), scores, generator)
    gates, _, prob = categorical_threshold(scores, 1.0, 1 / 11, True, noise)
    assert torch.unique(gates, dim=0).shape[0] == 1
    assert torch.unique(prob, dim=0).shape[0] == 1


class NonlinearFixture(torch.nn.Module):
    """Predict squared scalar context to expose invalid decoder-of-mean averaging."""

    def node_states(self) -> torch.Tensor:
        """Provide a fixed three-node graph boundary."""
        return torch.zeros(3, 1)

    def components(
        self,
        ids: torch.Tensor,
        nodes: torch.Tensor,
        noise: torch.Tensor | None = None,
        force_noise: bool = False,
        pooling: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Use one shared noise value as the context; no labels are available."""
        assert noise is not None
        return {"context": noise[:, :1].expand(len(ids), 1)}

    def decode(self, control: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Return a nonlinear function whose expectation differs from f(E[context])."""
        return context.square()


def test_mc_averages_predictions_without_accessing_labels() -> None:
    """A nonlinear decoder must run inside Monte Carlo; inputs omit all targets."""
    dataset = {
        "group_node": torch.tensor([0, 1]),
        "group_control": torch.tensor([0, 0]),
        "controls": torch.zeros(1, 1),
        "group_count": torch.tensor([2, 3]),
    }
    snapshots, _, context = predict(
        NonlinearFixture(), dataset, 2, draws=64, keep_prefixes=True
    )
    assert set(snapshots) == {16, 64}
    assert not torch.allclose(snapshots[64], context.square())
    assert torch.equal(snapshots[64][0], snapshots[64][1])


def test_equal_counts_not_equal_supports() -> None:
    """Vector diagnostics distinguish selection identity instead of only cardinality."""
    assert matrix_report(torch.ones(3, 4))["unique_rows"] == 1
    assert matrix_report(torch.eye(3))["unique_rows"] == 3


def test_checkpoint_restores_optimizer_and_rng(tmp_path: Path) -> None:
    """Splitting two tiny optimization steps at an atomic checkpoint preserves state."""
    model = fixture_model().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    order = torch.Generator().manual_seed(67)
    inputs = torch.randn(8, 6)
    labels = torch.arange(8) % 4

    def step(
        current: SelectorModel, opt: torch.optim.Optimizer, rng: torch.Generator
    ) -> None:
        """Exercise shuffled rows, dropout and isolated selector randomness together."""
        rows = torch.randperm(8, generator=rng)
        pred, _ = current(inputs[rows], labels[rows])
        opt.zero_grad(set_to_none=True)
        pred.square().mean().backward()
        opt.step()

    step(model, optimizer, order)
    saved = {
        "model": copy.deepcopy(model.state_dict()),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "rng": rng_state(model, order),
    }
    atomic_save(tmp_path / "last.pt", saved)
    step(model, optimizer, order)
    restored = fixture_model().train()
    opt = torch.optim.AdamW(restored.parameters(), lr=0.001)
    obj = torch.load(tmp_path / "last.pt", weights_only=False)
    restored.load_state_dict(obj["model"])
    opt.load_state_dict(obj["optimizer"])
    restore_rng(obj["rng"], restored, order)
    step(restored, opt, order)
    for a, b in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_resume_rejects_changes_and_confirmation_ignores_test() -> None:
    """Changed source cannot resume, and test scores cannot authorize confirmation."""
    validate_resume({"config": {"v": 1}, "identity": {"v": 2}}, {"v": 1}, {"v": 2})
    with pytest.raises(ValueError):
        validate_resume({"config": {"v": 1}, "identity": {"v": 2}}, {"v": 1}, {"v": 3})
    baseline = {"arm": "hard_gumbel", "validation": {PRIMARY: 0.4}}
    candidate = {
        "arm": "weighted_deterministic",
        "validation": {PRIMARY: 0.401},
        "conditioning": {"contexts": {"unique_rows": 82}},
        "HOLD": 0.99,
    }
    assert not choose_confirmation([baseline, candidate])["confirmation_required"]
    candidate["validation"][PRIMARY] = 0.405
    assert choose_confirmation([baseline, candidate])["confirmation_required"]
    candidate["conditioning"]["contexts"]["unique_rows"] = 1
    assert not choose_confirmation([baseline, candidate])["confirmation_required"]


def test_parent_source_receipt_resolution() -> None:
    """Actual absolute provenance keys must resolve uniquely, never by first match."""
    from tools.paper_reproduction.selector_experiment.diagnostics import (
        expected_source_digest,
    )

    relative = Path("tools/paper_reproduction/v1_fidelity/model.py")
    absolute = "/home/machina/actions-runner/_work/rico-rebuild/rico-rebuild/" + str(
        relative
    )
    assert expected_source_digest({absolute: "abc"}, relative) == "abc"
    assert expected_source_digest({str(relative): "abc"}, relative) == "abc"
    with pytest.raises(ValueError):
        expected_source_digest(
            {absolute: "abc", "/other/" + str(relative): "xyz"}, relative
        )
    with pytest.raises(ValueError):
        expected_source_digest({}, relative)
