"""Full176 biological scaling probes; no compression or Family anchor."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from rico.domain.direct_identity_metric import DirectIdentityMetricStudent


class BalancedIdentityMetricStudent(DirectIdentityMetricStudent):
    def __init__(self, core, mode="none", gram_coefficient=.1):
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
        return torch.cat((torch.exp(a/2).expand(64), torch.exp(-a/2).expand(112)))

    def biology(self, identity):
        if self.balance_mode == "pre":
            return F.normalize(identity*self.scales(), dim=1)
        value = F.normalize(identity, dim=1)
        return value*self.scales() if self.balance_mode == "post" else value

    def embed(self, response, identity):
        if response.shape[-1] != 128 or identity.shape[-1] != 176:
            raise ValueError("Expected response128 and biological176")
        value = torch.cat((F.normalize(response, dim=1), self.biology(identity)), 1)
        return F.normalize(F.linear(value, self.matrix), dim=1)

    def penalty(self):
        return self.gram_coefficient*(self.matrix.T@self.matrix-self.eye).square().sum()/304
