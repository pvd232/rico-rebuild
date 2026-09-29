"""Original spectral response-message operator added to an unchanged MIL core.

The split first affine layer is algebraically the 176+64 concatenated layer,
while preserving the exact 176-wide baseline matmul when the addition is zero.
Teacher conditioning and the learned biological similarity head are unchanged.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class StagedGraphStudent(nn.Module):
    def __init__(self, baseline: nn.Module, use_text: bool):
        super().__init__()
        self.student = baseline.student
        self.metric = baseline.metric
        self.register_buffer('metric_origin', baseline.metric_origin.detach().clone())
        self.use_text = use_text
        device = self.metric.weight.device
        with torch.random.fork_rng(devices=[device.index or 0]):
            self.graph_input = nn.Linear(64, self.student.body[0].out_features, bias=False, device=device)
            self.msg = nn.Linear(64, 64, bias=False, device=device)
            self.text_projection = nn.Linear(64, 64, bias=False, device=device)
        nn.init.zeros_(self.graph_input.weight)
        nn.init.eye_(self.msg.weight)
        nn.init.zeros_(self.text_projection.weight)
        self.text_projection.requires_grad_(use_text)
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(.38 / .62), device=device))

    def graph_state(self, graph: dict[str, torch.Tensor]) -> torch.Tensor:
        observed = graph['observed']
        seed = graph['seed']
        if self.use_text:
            text_mask = torch.ones_like(observed) if getattr(self, 'text_on_observed', False) else ~observed
            seed = seed + self.text_projection(graph['text']) * text_mask[..., None]
        root, child = seed[:, 0], seed[:, 1:5]
        grandchildren = seed[:, 5:].reshape(-1, 4, 4, 64)
        alpha = self.alpha_logit.sigmoid()
        child_message = (graph['child_weight'][..., None] * grandchildren).sum(2)
        child_state = torch.where(observed[:, 1:5, None], child,
                                  child + alpha * self.msg(child_message - child))
        root_message = (graph['root_weight'][..., None] * child_state).sum(1)
        return root + alpha * self.msg(root_message - root)

    def forward(self, identity: torch.Tensor, graph: dict[str, torch.Tensor]) -> torch.Tensor:
        hidden = self.student.body[0](identity) + self.graph_input(self.graph_state(graph))
        for layer in list(self.student.body)[1:]:
            hidden = layer(hidden)
        prototype = F.normalize(self.student.proto(hidden), dim=1)
        router = torch.softmax(self.student.weight(hidden), dim=1)
        return F.normalize(router * prototype, dim=1)

    def anchor_loss(self) -> torch.Tensor:
        return .1 * (self.metric.weight - self.metric_origin).square().sum() / 64

    def graph_parameters(self):
        return [self.graph_input.weight, self.msg.weight, self.alpha_logit] + (
            [self.text_projection.weight] if self.use_text else [])
