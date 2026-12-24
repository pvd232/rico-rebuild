import torch
from torch import nn

from rico.domain.mil.region_alignment import (
    add_gradients,
    donor_alignment,
    donor_target,
    relation_parameters,
    selected_gradients,
)


def test_teacher_excludes_hidden_and_self():
    truth = torch.tensor(
        [[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [-1.0, 0.0, 1.0], [0.0, 1.0, -1.0]]
    )
    target = donor_target(
        truth, torch.tensor([0]), torch.tensor([True, False, False, True])
    )
    assert torch.equal(target[:, [0, 3]], torch.zeros(1, 2))
    assert target[0, 1] > target[0, 2]
    torch.testing.assert_close(target.sum(1), torch.ones(1))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = nn.Linear(2, 2, bias=False)
        self.target = nn.Linear(2, 2, bias=False)
        self.value = nn.Linear(2, 2, bias=False)
        self.attention = nn.Parameter(torch.ones(2))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.messages = nn.ModuleDict(
            {"region_to_gene": Attention(), "depmap": Attention()}
        )
        self.gate = nn.Parameter(torch.ones(12, 2))


def test_auxiliary_gradients_only_change_exact_region_branch():
    core = nn.Module()
    core.layers = nn.ModuleList([Layer(), Layer()])
    params = tuple(core.parameters())
    baseline = torch.stack([p.square().sum() for p in params]).sum()
    weights = torch.stack(
        [torch.stack([p.sum() for p in params]).sum(), params[0].sum()]
    ).softmax(0)[None]
    aux = donor_alignment(weights, torch.tensor([[0.25, 0.75]]))
    selected = selected_gradients(aux, relation_parameters(core))
    baseline.backward()
    before = {}
    for p in params:
        assert p.grad is not None
        before[id(p)] = p.grad.clone()
    add_gradients(selected)
    for name, p in core.named_parameters():
        assert p.grad is not None
        diff = p.grad - before[id(p)]
        if name.endswith(".gate"):
            assert not diff[:10].any() and not diff[11:].any()
        elif ".region_to_gene." not in name:
            assert not diff.any()
