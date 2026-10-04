"""Bounded process-activity input, jointly optimized with the response graph."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from rico.domain.joint_response_graph import JointResponseCore


class ProcessActivity(nn.Module):
    def __init__(self, exposure, channels, hidden_size, fit_hidden_norm, exposure_strength, rank=64):
        super().__init__()
        self.register_buffer('exposure', exposure, persistent=False)
        self.register_buffer('channels', channels, persistent=False)
        self.register_buffer('exposure_strength', exposure_strength, persistent=False)
        self.register_buffer('reference_norm', exposure.new_tensor(fit_hidden_norm))
        self.channel_logits = nn.Parameter(exposure.new_zeros(7))
        self.gain_logit = nn.Parameter(exposure.new_tensor(math.log(.2 / .8)))
        with torch.random.fork_rng(devices=[exposure.device]):
            torch.manual_seed(53091)
            self.program = nn.Parameter(F.normalize(torch.randn(exposure.shape[1], rank, device=exposure.device), dim=1))
            self.projection = nn.Linear(rank, hidden_size, bias=False, device=exposure.device)
            self.projection.weight.data /= self.projection.weight.data.norm()

    def forward(self, rows):
        program = self.program / self.program.norm(dim=1, keepdim=True).clamp_min(1.)
        projection = self.projection.weight / self.projection.weight.norm().clamp_min(1.)
        gates = self.channel_logits.softmax(0)[self.channels]
        states = self.exposure[rows] @ (gates[:, None] * program)
        message = F.linear(states, projection)
        # A fixed calibration in hidden-state units, learned bounded scalar,
        # and per-row unit norm keep annotation count/projection gain separate.
        return (.1 * self.gain_logit.sigmoid() * self.reference_norm
                * self.exposure_strength[rows, None] * F.normalize(message, dim=1, eps=1e-8))

    @torch.no_grad()
    def constrain(self):
        self.program.div_(self.program.norm(dim=1, keepdim=True).clamp_min(1.))
        self.projection.weight.div_(self.projection.weight.norm().clamp_min(1.))


class JointProcessCore(JointResponseCore):
    @classmethod
    def attach(cls, core, activity, root_to_row):
        core.__class__ = cls
        core.process_activity = activity
        core.process_enabled = activity is not None
        core.register_buffer('process_root_to_row', root_to_row, persistent=False)
        return core

    def preactivation(self, identity, graph):
        packs = graph.get('packs')
        if packs is None:
            raise ValueError('Process experiment requires precompiled GPU episode packs')
        values = [checkpoint(self.one, pack, False, use_reentrant=False, preserve_rng_state=False)
                  if torch.is_grad_enabled() else self.one(pack, False) for pack in packs]
        return self.student.body[0](identity) + self.graph_input(torch.cat(values))

    def forward(self, identity, graph):
        hidden = self.preactivation(identity, graph)
        if self.process_enabled:
            hidden = hidden + self.process_activity(self.process_root_to_row[graph['roots']])
        for layer in list(self.student.body)[1:]:
            hidden = layer(hidden)
        prototype = F.normalize(self.student.proto(hidden), dim=1)
        router = self.student.weight(hidden).softmax(1)
        return F.normalize(router * prototype, dim=1)

    @torch.no_grad()
    def constrain(self):
        super().constrain()
        if self.process_activity is not None:
            self.process_activity.constrain()
