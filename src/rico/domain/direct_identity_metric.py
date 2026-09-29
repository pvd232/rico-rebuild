"""Single learned retrieval metric on response128 and full biological176.

The biological input has no intermediate learned projection or Family64
anchor. Normalize the complete176 block once, concatenate with normalized
response128, then apply the same full304 matrix on queries and FIT donors.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class DirectIdentityMetricStudent(nn.Module):
    def __init__(self, core):
        super().__init__()
        if hasattr(core, 'metric') or hasattr(core, 'metric_origin'):
            raise ValueError('Remove the legacy H projection and anchor from the core')
        self.core = core
        self.graph_enabled = True
        device = next(core.parameters()).device
        self.matrix = nn.Parameter(torch.eye(304, device=device))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(.115), device=device))
        self.register_buffer('eye', torch.eye(304, device=device))

    def query(self, identity, graph):
        return self.core(identity, graph)

    def embed(self, response, identity):
        if response.shape[-1] != 128 or identity.shape[-1] != 176:
            raise ValueError('Expected response128 and biological176')
        value = torch.cat((F.normalize(response, dim=1), F.normalize(identity, dim=1)), 1)
        return F.normalize(F.linear(value, self.matrix), dim=1)

    def retrieve(self, query, identity, fit_identity, keys, memory, idx=None, hidden=None):
        logits = self.embed(query, identity) @ self.embed(keys, fit_identity).T
        logits = logits / self.log_temperature.exp()
        if hidden is not None:
            logits = logits.masked_fill(hidden[None], -torch.inf)
        if idx is not None:
            logits = logits.scatter(1, idx[:, None], -torch.inf)
        weights = logits.softmax(1)
        return weights @ memory, weights

    def penalty(self):
        return .1 * (self.matrix.T @ self.matrix - self.eye).square().sum() / 304
