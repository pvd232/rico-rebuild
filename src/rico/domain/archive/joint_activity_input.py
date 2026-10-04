"""Directed activity features enter the shared, jointly trained student input."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from rico.domain.joint_response_graph import JointResponseCore


class JointActivityCore(JointResponseCore):
    @classmethod
    def attach(cls, core, bank, root_to_activity, enabled):
        core.__class__ = cls
        core.activity_enabled = enabled
        if enabled:
            core.register_buffer('activity_bank', bank, persistent=False)
            core.register_buffer('root_to_activity', root_to_activity, persistent=False)
            # A null route participates in the convex mixture. No per-gene
            # bottleneck: the shared student sees all 5,000 outcome positions.
            core.activity_routes = nn.Parameter(bank.new_zeros(bank.shape[0] + 1))
            with torch.random.fork_rng(devices=[bank.device]):
                core.activity_input = nn.Linear(bank.shape[2], core.graph_input.out_features,
                                                bias=False, device=bank.device)
            nn.init.zeros_(core.activity_input.weight)
        return core

    def forward(self, identity, graph):
        packs = graph.get('packs')
        if packs is None:
            packs = [self.episode.prepare(graph['roots'][start:start + self.chunk],
                     graph.get('hidden'), graph.get('values'))
                     for start in range(0, len(identity), self.chunk)]
        if torch.is_grad_enabled():
            values = [checkpoint(self.one, pack, False, use_reentrant=False,
                                 preserve_rng_state=False) for pack in packs]
        else:
            values = [self.one(pack, False) for pack in packs]
        graph_value = torch.cat(values)
        hidden = self.student.body[0](identity) + self.graph_input(graph_value)
        if self.activity_enabled:
            activity = torch.einsum('k,kng->ng', self.activity_routes.softmax(0)[:-1], self.activity_bank)
            activity = torch.cat((activity, activity.new_zeros((1, activity.shape[1]))))
            activity = activity[self.root_to_activity[graph['roots']]]
            # This is another block of the SAME student input layer. Its output
            # traverses the shared nonlinear student and donor retrieval head.
            hidden = hidden + self.activity_input(activity)
        for layer in list(self.student.body)[1:]:
            hidden = layer(hidden)
        prototype = F.normalize(self.student.proto(hidden), dim=1)
        router = self.student.weight(hidden).softmax(1)
        return F.normalize(router * prototype, dim=1)
