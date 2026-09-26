"""Check the global-to-rooted candidate revision without claiming author-code parity."""

import torch
from torch import nn

from tools.paper_reproduction.rebuttal_source.model import RebuttalModel
from tools.paper_reproduction.v1_fidelity.model import ModelConfig


def fixture(scope: str):
    """Exercise the real selector on controlled scores without loading a GNN."""
    model = RebuttalModel.__new__(RebuttalModel)
    nn.Module.__init__(model)
    model.scope = scope
    model.config = ModelConfig()
    model.threshold = 0.1
    model.training_noise = True
    model.register_buffer(
        "semantics", torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    )
    model.semantic_projection = nn.Identity()
    model.score_query = nn.Linear(2, 2, bias=False)
    model.score_node = nn.Identity()
    model.score_output = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.score_query.weight.copy_(torch.eye(2))
        model.score_output.weight.fill_(0.1)
    model.register_buffer("candidates", torch.tensor([[0, 1, 2], [3, 4, 5], [0, 0, 0]]))
    model.register_buffer(
        "candidate_mask",
        torch.tensor([[1, 1, 1], [1, 1, 1], [0, 0, 0]], dtype=torch.bool),
    )
    model.selector_rng = torch.Generator().manual_seed(73)
    return model.eval()


def test_normalization_is_over_eligible_nodes_not_global_universe():
    """Diffuse global probabilities select nothing; local probabilities retain eligible nodes."""
    nodes = torch.zeros(100, 2)
    ids = torch.tensor([0, 1])
    global_output = fixture("global").components(ids, nodes)
    rooted = fixture("rooted").components(ids, nodes)
    assert global_output["selected_nodes"].tolist() == [0, 0]
    assert rooted["selected_nodes"].tolist() == [3, 3]
    torch.testing.assert_close(rooted["probability"].sum(-1), torch.ones(2))


def test_rooted_context_obeys_candidates_and_control_semantics():
    """A perturbation cannot pool nodes outside its input-only neighborhood; controls stay empty."""
    model = fixture("rooted")
    nodes = torch.zeros(100, 2)
    nodes[:3] = torch.tensor([0.2, 0.0])
    nodes[3:6] = torch.tensor([0.0, 0.2])
    ids = torch.arange(3)
    fields = model.components(ids, nodes)
    torch.testing.assert_close(
        fields["alignment_context"][:2], torch.tensor([[0.2, 0.0], [0.0, 0.2]])
    )
    assert fields["selected_nodes"].tolist() == [3, 3, 0]
    assert torch.equal(fields["alignment_context"][-1], torch.zeros(2))
    changed = nodes.clone()
    changed[6:] = 1000.0
    torch.testing.assert_close(
        model.components(ids, changed)["alignment_context"],
        fields["alignment_context"],
        rtol=0,
        atol=0,
    )


def test_local_context_still_backpropagates_through_scoring():
    """Locality must not disconnect relevance scores from the downstream objective."""
    model = fixture("rooted")
    nodes = torch.arange(200).reshape(100, 2).float() / 100
    result = model.components(torch.tensor([0, 1]), nodes)
    result["alignment_context"].square().sum().backward()
    assert model.score_output.weight.grad is not None
    assert torch.isfinite(model.score_output.weight.grad).all()
    assert model.score_output.weight.grad.abs().sum() > 0


def test_rooted_does_not_guarantee_nonempty_or_hide_fallback():
    """Strict T=.1 may still empty an 11-node neighborhood; do not claim a universal fix."""
    model = fixture("rooted")
    model.candidates = torch.arange(11).expand(3, -1).clone()
    model.candidate_mask = torch.ones(3, 11, dtype=torch.bool)
    fields = model.components(torch.tensor([0, 1]), torch.zeros(100, 2))
    assert fields["selected_nodes"].tolist() == [0, 0]
