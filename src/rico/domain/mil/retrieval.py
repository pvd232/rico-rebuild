"""Donor retrieval from response coordinates and biological priors."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class DonorRetrieval(nn.Module):
    """Retrieve donor response values through a shared learned similarity map."""

    def __init__(self, core):
        super().__init__()
        if hasattr(core, "metric") or hasattr(core, "metric_origin"):
            raise ValueError(
                "The retrieval core requires a query projection without an anchor"
            )
        self.core = core
        self.graph_enabled = True
        device = next(core.parameters()).device
        self.matrix = nn.Parameter(torch.eye(304, device=device))
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(0.115), device=device)
        )
        self.register_buffer("eye", torch.eye(304, device=device))

    def query(self, identity, graph):
        return self.core(identity, graph)

    def embed(self, response, identity):
        if response.shape[-1] != 128 or identity.shape[-1] != 176:
            raise ValueError("Expected response128 and biological176")
        value = torch.cat(
            (F.normalize(response, dim=1), F.normalize(identity, dim=1)), 1
        )
        return F.normalize(F.linear(value, self.matrix), dim=1)

    def retrieve(
        self, query, identity, fit_identity, keys, memory, idx=None, hidden=None
    ):
        logits = self.embed(query, identity) @ self.embed(keys, fit_identity).T
        logits = logits / self.log_temperature.exp()
        if hidden is not None:
            logits = logits.masked_fill(hidden[None], -torch.inf)
        if idx is not None:
            logits = logits.scatter(1, idx[:, None], -torch.inf)
        weights = logits.softmax(1)
        return weights @ memory, weights

    def penalty(self):
        return 0.1 * (self.matrix.T @ self.matrix - self.eye).square().sum() / 304


class PriorWeightedDonorRetrieval(DonorRetrieval):
    """Learn the relative contribution of Family64 and Interaction112 priors."""

    def __init__(self, core, mode="none", gram_coefficient=0.1):
        super().__init__(core)
        if mode not in ("none", "post", "pre"):
            raise ValueError(mode)
        self.balance_mode = mode
        self.gram_coefficient = float(gram_coefficient)
        if mode != "none":
            self.log_family_interaction_ratio = nn.Parameter(self.matrix.new_zeros(()))

    def scales(self):
        if self.balance_mode == "none":
            return self.matrix.new_ones(176)
        a = self.log_family_interaction_ratio
        return torch.cat((torch.exp(a / 2).expand(64), torch.exp(-a / 2).expand(112)))

    def biology(self, identity):
        if self.balance_mode == "pre":
            return F.normalize(identity * self.scales(), dim=1)
        value = F.normalize(identity, dim=1)
        return value * self.scales() if self.balance_mode == "post" else value

    def embed(self, response, identity):
        if response.shape[-1] != 128 or identity.shape[-1] != 176:
            raise ValueError("Expected response128 and biological176")
        value = torch.cat((F.normalize(response, dim=1), self.biology(identity)), 1)
        return F.normalize(F.linear(value, self.matrix), dim=1)

    def penalty(self):
        return (
            self.gram_coefficient
            * (self.matrix.T @ self.matrix - self.eye).square().sum()
            / 304
        )
