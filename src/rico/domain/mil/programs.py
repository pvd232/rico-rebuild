"""Typed process seeding, pooling and learned composition in fixed response space."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import override

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def spectral(w: torch.Tensor) -> torch.Tensor:
    return torch.linalg.eigvalsh(w.T @ w)[-1].clamp_min(0).sqrt()


class DirectActivities(nn.Module):
    nodes: torch.Tensor
    roles: torch.Tensor
    values: torch.Tensor

    def __init__(self, graph: Mapping[str, np.ndarray], device: torch.device) -> None:
        super().__init__()
        self.n_states = len(graph["state_ids"])
        counts = np.bincount(graph["seed_query"], minlength=len(graph["hgnc_ids"]))
        shape = (len(counts), max(1, int(counts.max())))
        nodes, roles = np.zeros(shape, np.int64), np.zeros(shape, np.int64)
        values, cursor = np.zeros(shape, np.float32), np.zeros(len(counts), np.int64)
        for q, n, r, v in zip(
            graph["seed_query"],
            graph["seed_node"],
            graph["seed_role"],
            graph["seed_value"],
        ):
            k = cursor[q]
            nodes[q, k] = n
            roles[q, k] = r
            values[q, k] = v
            cursor[q] += 1
        for name, value in (("nodes", nodes), ("roles", roles), ("values", values)):
            self.register_buffer(
                name, torch.as_tensor(value, device=device), persistent=False
            )
        self.seed_logits = nn.Parameter(torch.zeros(7, device=device))
        self.seed_logits.data[3:] = math.atanh(-0.1)

    @override
    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        effects = torch.cat(
            (
                -self.seed_logits[:2].sigmoid(),
                self.seed_logits[2:3].sigmoid(),
                self.seed_logits[3:].tanh(),
            )
        )
        value = self.values[queries] * effects[self.roles[queries]]
        seed = value.new_zeros(len(queries), self.n_states).scatter_add(
            1, self.nodes[queries], value
        )
        return seed.tanh()


class ProcessProgramEncoder(nn.Module):
    process_nodes: torch.Tensor
    pool_index: torch.Tensor
    pool_count: torch.Tensor
    basis: torch.Tensor
    field_scale: torch.Tensor

    def __init__(
        self,
        graph: Mapping[str, np.ndarray],
        basis: torch.Tensor,
        rank: int = 32,
        *,
        depth: int = 0,
        fields: int = 1,
        fallback: str = "pooled",
    ) -> None:
        super().__init__()
        if depth != 0 or fields != 1 or fallback != "pooled":
            raise ValueError("Unsupported process architecture")
        self.fields = fields
        self.n_genes = len(basis)
        self.activities_encoder = DirectActivities(graph, basis.device)
        nodes = np.flatnonzero(
            np.isin(graph["state_ids"], graph.get("process_ids", []))
            | (graph["process_group"] >= 0)
        )
        groups = graph["process_group"][nodes].copy()
        groups[groups < 0] = int(graph["process_group"].max()) + 1
        unique, inverse = np.unique(groups, return_inverse=True)
        for name, value in (
            ("process_nodes", nodes),
            ("pool_index", inverse),
            ("pool_count", np.bincount(inverse).astype(np.float32)),
        ):
            self.register_buffer(
                name, torch.as_tensor(value, device=basis.device), persistent=False
            )
        self.register_buffer("basis", basis.detach().clone())
        self.register_buffer("field_scale", basis.new_ones(()))
        self.U = nn.Parameter(basis.new_zeros(len(unique), rank))
        self.A = nn.Parameter(basis.new_zeros(basis.shape[1], rank))

    def states(self, queries: torch.Tensor) -> torch.Tensor:
        encoder = self.activities_encoder
        return encoder(queries)

    def activities(self, queries: torch.Tensor) -> torch.Tensor:
        states = self.states(queries).index_select(1, self.process_nodes)
        pooled = (
            states.new_zeros(len(states), len(self.pool_count)).index_add(
                1, self.pool_index, states
            )
            / self.pool_count
        )
        return F.normalize(pooled, dim=1, eps=1e-8)

    def coefficients(self, queries: torch.Tensor) -> torch.Tensor:
        state = self.states(queries).index_select(1, self.process_nodes)
        pooled = (
            state.new_zeros(len(state), len(self.pool_count)).index_add(
                1, self.pool_index, state
            )
            / self.pool_count
        )
        z = F.normalize(pooled, dim=1, eps=1e-8) @ self.U
        return z

    def gene_basis(self) -> torch.Tensor:
        loadings = self.basis @ self.A
        return loadings

    def forward_with_basis(
        self, queries: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        z = self.coefficients(queries)
        raw = (z @ v.T)[..., None]
        rms = raw.square().mean(1, keepdim=True).clamp_min(1e-20).sqrt()
        return raw / torch.maximum(rms, self.field_scale)

    @override
    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        return self.forward_with_basis(queries, self.gene_basis())

    @torch.no_grad()
    def constrain(self) -> None:
        for w in (self.U, self.A):
            w.div_((spectral(w) / 1.5).clamp_min(1.0))
