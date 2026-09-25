"""Prior-only residual identity; the downstream Hopfield adapter is separate.

The cached supervised ridge identity is a fixed skip connection. Source encoders,
fusion and existing-edge context are learned; both output heads initialize to zero.
No response values enter this module. No global pooling or donor masking occurs.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class RidgeResidualIdentity(nn.Module):
    """Emit canonical 64D identity, not Hopfield-aligned retrieval embeddings."""

    def __init__(self, widths: dict[str, int], mode: str) -> None:
        super().__init__()
        if mode not in ('ridge', 'self', 'mean', 'learned'):
            raise ValueError('unknown residual mode: ' + mode)
        self.mode = mode
        self.sources = nn.ModuleDict({name: nn.Sequential(
            nn.Linear(width, 64), nn.GELU(), nn.LayerNorm(64),
            nn.Linear(64, 32), nn.GELU()) for name, width in widths.items()})
        self.fusion = nn.Sequential(nn.Linear(32 * len(widths), 128), nn.GELU(),
                                    nn.LayerNorm(128), nn.Linear(128, 64), nn.LayerNorm(64))
        self.self_readout = nn.Linear(64, 64)
        self.context_readout = nn.Linear(64, 64, bias=False)
        self.edge_query = nn.Linear(64, 32, bias=False)
        self.edge_key = nn.Linear(64, 32, bias=False)
        # Construct identical tensors for all arms before disabling unused pieces.
        nn.init.zeros_(self.self_readout.weight)
        nn.init.zeros_(self.self_readout.bias)
        nn.init.zeros_(self.context_readout.weight)
        if mode == 'ridge':
            self.requires_grad_(False)
        elif mode == 'self':
            self.context_readout.requires_grad_(False)
            self.edge_query.requires_grad_(False)
            self.edge_key.requires_grad_(False)
        elif mode == 'mean':
            self.edge_query.requires_grad_(False)
            self.edge_key.requires_grad_(False)

    def encode_priors(self, priors: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.fusion(torch.cat([module(priors[name])
                                      for name, module in self.sources.items()], dim=1))

    def context_weights(self, h: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if adjacency.dtype != torch.bool or adjacency.shape != (len(h), len(h)):
            raise ValueError('adjacency must be a square boolean matrix in node order')
        if self.mode == 'mean':
            return adjacency.to(h.dtype) / adjacency.sum(1, keepdim=True).clamp_min(1)
        if self.mode != 'learned':
            return torch.zeros(adjacency.shape, dtype=h.dtype, device=h.device)
        score = (self.edge_query(h) @ self.edge_key(h).T) / math.sqrt(32)
        # Nonedges are absent from message passing, NOT excluded from retrieval.
        score = score.masked_fill(~adjacency, -1e9)
        weight = F.softmax(score, dim=1) * adjacency.to(h.dtype)
        # Isolated nodes have identically zero context, rather than NaN messages.
        return weight

    def forward(self, priors: dict[str, torch.Tensor], ridge: torch.Tensor,
                adjacency: torch.Tensor) -> torch.Tensor:
        if self.mode == 'ridge':
            return ridge
        h = self.encode_priors(priors)
        delta = self.self_readout(h)
        if self.mode in ('mean', 'learned'):
            message = self.context_weights(h, adjacency) @ h
            delta = delta + self.context_readout(message)
        # No post-addition normalization: initialization is exactly the old identity.
        return ridge + delta
