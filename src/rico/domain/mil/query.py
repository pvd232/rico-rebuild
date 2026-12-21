"""Retrieval query projection and resident response-context encoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from .inputs import FeatureLayout


class RetrievalQuery(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int = 256, latent_dim: int = 128
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.body = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.query_projection = nn.Linear(hidden_dim, latent_dim)

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.query_projection(hidden), dim=1)

    @override
    def forward(self, identity: torch.Tensor) -> torch.Tensor:
        return self.project(self.body(identity))


class QueryBackbone(nn.Module):
    """Query projection and the graph maps used to construct the encoder."""

    def __init__(
        self,
        layout: FeatureLayout,
        *,
        latent_dim: int = 128,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.layout = layout
        self.student = RetrievalQuery(layout.identity, latent_dim=latent_dim).to(device)
        execution_device = next(self.student.parameters()).device
        devices: list[int] = (
            [execution_device.index or 0] if execution_device.type == "cuda" else []
        )
        with torch.random.fork_rng(devices=devices):
            self.graph_input = nn.Linear(64, 256, bias=False, device=device)
            self.text_projection = nn.Linear(64, 64, bias=False, device=device)
            nn.init.zeros_(self.graph_input.weight)
            nn.init.zeros_(self.text_projection.weight)
