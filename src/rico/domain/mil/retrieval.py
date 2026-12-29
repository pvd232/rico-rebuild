"""Donor retrieval with learned Family and interaction prior weighting."""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from .decoder import FixedBasisDecoder
from .graph_encoder import RegulatoryGraphEncoder
from .learned_identity import LearnedIdentity
from .programs import ProcessProgramEncoder
from .tensors import GraphDescriptor


class PriorWeightedDonorRetrieval(nn.Module):
    """Normalize the weighted priors before the shared response/prior projection."""

    activity: ProcessProgramEncoder
    shared_decoder: FixedBasisDecoder
    eye: torch.Tensor

    def __init__(self, core: RegulatoryGraphEncoder) -> None:
        super().__init__()
        self.core = core
        self.coefficient_head: nn.Linear | None = None
        self.learned_identity: LearnedIdentity | None = None
        device = next(core.parameters()).device
        self.layout = layout = core.layout
        if cast(nn.Linear, core.student.body[0]).in_features != layout.identity:
            raise ValueError(
                "Query input differs from the combined Family and STRING width"
            )
        self.response_width = core.student.latent_dim
        width = self.response_width + layout.identity
        self.matrix = nn.Parameter(torch.eye(width, device=device))
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(0.115), device=device)
        )
        self.register_buffer("eye", torch.eye(width, device=device))
        self.log_family_interaction_ratio = nn.Parameter(self.matrix.new_zeros(()))

    def use_direct_coefficients(self, width: int) -> None:
        """Replace learned donor weights with a linear map on the masked query."""
        self.coefficient_head = nn.Linear(
            self.response_width, width, device=self.matrix.device
        )
        for parameter in (
            self.matrix,
            self.log_temperature,
            self.log_family_interaction_ratio,
        ):
            parameter.requires_grad_(False)

    def query(self, identity: torch.Tensor, graph: GraphDescriptor) -> torch.Tensor:
        return self.core(identity, graph)

    def scales(self) -> torch.Tensor:
        a = self.log_family_interaction_ratio
        return torch.cat(
            (
                torch.exp(a / 2).expand(self.layout.family),
                torch.exp(-a / 2).expand(self.layout.interaction),
            )
        )

    def embed(self, response: torch.Tensor, identity: torch.Tensor) -> torch.Tensor:
        if (
            response.shape[-1] != self.response_width
            or identity.shape[-1] != self.layout.identity
        ):
            raise ValueError(
                "Response key or perturbation features have the wrong width"
            )
        biology = F.normalize(identity * self.scales(), dim=1)
        value = torch.cat((F.normalize(response, dim=1), biology), 1)
        return F.normalize(F.linear(value, self.matrix), dim=1)

    def retrieve(
        self,
        query: torch.Tensor,
        identity: torch.Tensor,
        fit_identity: torch.Tensor,
        keys: torch.Tensor,
        memory: torch.Tensor,
        idx: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
        *,
        gene_temperature_multiplier: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.coefficient_head is not None:
            raise ValueError("Direct prediction must bypass donor retrieval")
        logits = self.embed(query, identity) @ self.embed(keys, fit_identity).T
        logits = logits / self.log_temperature.exp()
        if hidden is not None:
            logits = logits.masked_fill(hidden[None], -torch.inf)
        if idx is not None:
            logits = logits.scatter(1, idx[:, None], -torch.inf)
        # The coefficient loss uses the learned temperature. Applying the gene
        # multiplier before softmax keeps masked logits at minus infinity and
        # avoids differentiating a fractional power of zero.
        weights = logits.softmax(1)
        gene_weights = (
            weights
            if gene_temperature_multiplier == 1
            else (logits / gene_temperature_multiplier).softmax(1)
        )
        return weights @ memory, gene_weights
