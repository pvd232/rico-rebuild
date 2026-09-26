"""Check paired loss interpretations without author-data training."""

from dataclasses import replace

import torch

from tools.paper_reproduction.sprints.reduction_intervention import ARMS, CHECKS, STEPS
from tools.paper_reproduction.v1_fidelity.model import AdaPertV1, ModelConfig


def test_only_reconstruction_reduction_changes() -> None:
    """Gene mean rescales reconstruction only; auxiliary terms and parameters are identical."""
    torch.manual_seed(51)
    edge = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    semantic = torch.randn(5, 8)
    semantic[-1] = 0
    config = ModelConfig(latent_dim=4, graph_layers=1, hidden_dim=8, dropout=0.0)
    model = AdaPertV1(edge, 4, semantic, 6, config).eval()
    control = torch.randn(4, 6)
    ids = torch.arange(4)
    truth = torch.randn(4, 6)
    deg = torch.tensor([[True, False, True, False, True, False]]).repeat(4, 1)
    pred, fields = model(control, ids)
    total_sum, terms_sum = model.loss(pred, truth, control, deg, fields, 0.5)
    state = {n: v.detach().clone() for n, v in model.state_dict().items()}
    model.config = replace(config, reconstruction_reduction="mean_genes_mean_cells")
    total_mean, terms_mean = model.loss(pred, truth, control, deg, fields, 0.5)
    assert torch.allclose(terms_sum["reconstruction"] / 6, terms_mean["reconstruction"])
    for key in ("nonDEG_Huber_sum", "response_alignment"):
        assert torch.equal(terms_sum[key], terms_mean[key])
    assert torch.allclose(
        total_sum - total_mean, terms_sum["reconstruction"] * (1 - 1 / 6)
    )
    for name, value in model.state_dict().items():
        if value.is_sparse:
            assert torch.equal(
                value.coalesce().indices(), state[name].coalesce().indices()
            )
            assert torch.equal(
                value.coalesce().values(), state[name].coalesce().values()
            )
        else:
            assert torch.equal(value, state[name])


def test_sprint_has_fixed_two_arm_update_budget() -> None:
    """Only the two declared reductions run; the endpoint is not called convergence."""
    assert ARMS == ("sum_genes_mean_cells", "mean_genes_mean_cells")
    assert CHECKS == (0, 256, 512, 1024)
    assert STEPS == 1024
