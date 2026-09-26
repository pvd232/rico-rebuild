"""Counterexamples for explicitly separated decoder and alignment semantics."""

import torch

from tools.paper_reproduction.sprints.semantic_decoder_model import SemanticDecoderModel
from tools.paper_reproduction.v1_fidelity.model import ModelConfig


def test_new_semantic_path_starts_zero_but_receives_gradient() -> None:
    """The added path cannot alter baseline outputs at initialization, but can learn."""
    edge = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    semantics = torch.randn(5, 7)
    semantics[-1] = 0
    config = ModelConfig(latent_dim=4, graph_layers=1, hidden_dim=8, dropout=0)
    torch.manual_seed(17)
    baseline = SemanticDecoderModel(edge, 4, semantics, 6, config, False).eval()
    torch.manual_seed(17)
    enabled = SemanticDecoderModel(edge, 4, semantics, 6, config, True).eval()
    assert all(
        torch.equal(a, b)
        for a, b in zip(baseline.parameters(), enabled.parameters(), strict=True)
    )
    control = torch.randn(4, 6)
    ids = torch.arange(4)
    truth = torch.randn(4, 6)
    p0, e0 = baseline(control, ids)
    p1, e1 = enabled(control, ids)
    torch.testing.assert_close(p0, p1, rtol=0, atol=0)
    assert e1["alignment_context"].shape == (4, 4) and e1["context"].shape == (4, 8)
    deg = torch.ones(4, 6, dtype=torch.bool)
    loss0, t0 = baseline.loss(p0, truth, control, deg, e0, 0.5)
    loss1, t1 = enabled.loss(p1, truth, control, deg, e1, 0.5)
    torch.testing.assert_close(
        t0["response_alignment"], t1["response_alignment"], rtol=0, atol=0
    )
    loss0.backward()
    loss1.backward()
    assert baseline.decoder[0].weight.grad[:, -4:].abs().sum() == 0
    assert enabled.decoder[0].weight.grad[:, -4:].abs().sum() > 0
