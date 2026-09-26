"""Focused source-fusion and segmented execution checks; no paper-score assertions."""

import random

import numpy as np
import pytest
import torch
from torch import nn

from tools.paper_reproduction.rebuttal_source.model import (
    RebuttalModel,
    SemanticNodeEmbedding,
)
from tools.paper_reproduction.rebuttal_source.train import (
    evaluation_due,
    restore_snapshot,
    snapshot,
)


def test_live_semantic_addition_and_missing_rows():
    """Semantic projection remains trainable and zero-missing nodes retain identities."""
    learned = nn.Embedding(3, 4)
    semantic = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
    fusion = SemanticNodeEmbedding(learned, semantic)
    ids = torch.arange(3)
    before = fusion(ids)
    torch.testing.assert_close(before, learned(ids) + fusion.projection(semantic))
    torch.testing.assert_close(before[1], learned(ids)[1], rtol=0, atol=0)
    before.sum().backward()
    assert fusion.learned.weight.grad is not None
    assert fusion.projection.weight.grad is not None
    with torch.no_grad():
        fusion.projection.weight.add_(1)
    assert not torch.equal(before[0], fusion(ids)[0])
    torch.testing.assert_close(before[1], fusion(ids)[1], rtol=0, atol=0)


def test_semantics_reject_mismatched_axis():
    """Node-semantic rows cannot be silently assigned to a different node universe."""
    with pytest.raises(ValueError):
        SemanticNodeEmbedding(nn.Embedding(3, 4), torch.zeros(2, 3))


def test_fixed_evaluation_schedule():
    """Interrupting at step127 must not add scheduler or validation steps."""
    assert evaluation_due(0, [])
    assert not evaluation_due(0, [{"step": 0}])
    assert not evaluation_due(127, [{"step": 0}])
    assert evaluation_due(512, [{"step": 0}])
    assert not evaluation_due(512, [{"step": 512}])


def test_actual_snapshot_resume(tmp_path):
    """Actual snapshot/restore preserves optimizer, scheduler and stochastic next step."""
    torch.manual_seed(14)
    random.seed(14)
    np.random.seed(14)
    model = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.2), nn.Linear(4, 2))
    model.selector_rng = torch.Generator().manual_seed(72)
    rows = torch.Generator().manual_seed(81)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt)
    x = torch.arange(32).reshape(8, 4).float() / 32

    def step():
        """Exercise dropout, row order and selector randomness together."""
        idx = torch.randperm(8, generator=rows)
        y = model(x[idx] + torch.rand(8, 4, generator=model.selector_rng) * 0.01)
        opt.zero_grad()
        y.square().mean().backward()
        opt.step()

    step()
    scheduler.step(0.3)
    saved = snapshot(
        model,
        opt,
        scheduler,
        1,
        0,
        64,
        torch.arange(8),
        [],
        {},
        {"key": "fixed"},
        rows,
        {"loss": 3.0},
        1,
    )
    path = tmp_path / "state.pt"
    torch.save(saved, path)
    step()
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    saved = torch.load(path, weights_only=False)
    restore_snapshot(saved, model, opt, scheduler, rows)
    step()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
    assert saved["totals"] == {"loss": 3.0} and saved["batches"] == 1


@pytest.mark.parametrize("scope", ["global", "rooted"])
def test_full_predictor_with_released_gat(scope):
    """Actual GAT receives live semantics; controls and weighted support remain valid."""
    pytest.importorskip("torch_geometric")
    torch.manual_seed(15)
    n = 6
    semantics = torch.randn(4, 3072)
    semantics[-1] = 0
    data = {
        "metadata": {"graph_nodes": n, "genes": list(range(8))},
        "edge": torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]]),
        "semantics": semantics,
        "node_semantics": torch.randn(n, 3072),
        "candidates": torch.tensor([[0, 1], [1, 2], [2, 3], [0, 0]]),
        "candidate_mask": torch.tensor(
            [[1, 1], [1, 1], [1, 1], [0, 0]], dtype=torch.bool
        ),
    }
    model = RebuttalModel(data, scope, device="cpu").eval()
    nodes = model.node_states()
    ids = torch.arange(4)
    control = torch.randn(4, 8)
    output, extra = model(control, ids, nodes)
    assert output.shape == (4, 8) and extra["context"].shape == (4, 3136)
    assert torch.isfinite(output).all() and extra["selected_nodes"][-1] == 0
    assert torch.equal(extra["alignment_context"][-1], torch.zeros(64))
    assert (extra["pool_mass"] <= 1 + 1e-6).all()
    prediction, extra = model(control, ids, nodes)
    truth = torch.randn_like(prediction)
    deg = torch.ones_like(truth, dtype=torch.bool)
    loss, _ = model.loss(prediction, truth, control, deg, extra, 0.2)
    loss.backward()
    assert model.structural.pert_embeddings.projection.weight.grad is not None
    assert model.structural.pert_embeddings.learned.weight.grad is not None
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )
