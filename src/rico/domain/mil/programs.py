"""Typed process seeding, pooling and learned composition in fixed response space."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import cast, override

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig, ProcessRepresentation, ProcessRouting
from .process_propagation import DirectedProcessPropagation

PROCESS_SOURCES = (
    "REACTOME:",
    "CORUM:",
    "MITOPATH:",
    "v2:functional:",
    "v2:machinery:",
    "v2:rna:",
)


def process_sources(graph: Mapping[str, np.ndarray]) -> np.ndarray:
    """Assign each state to exactly one of the six P7 source families."""
    states = graph["state_ids"].astype(str)
    matches = np.stack([np.char.startswith(states, p) for p in PROCESS_SOURCES])
    if not np.all(matches.sum(0) == 1):
        raise ValueError("P7 requires a known source family for every process state")
    return matches.argmax(0)


def validate_process_graph(graph: Mapping[str, np.ndarray]) -> None:
    """Validate the array schema and intervention indexes before importing a P7 graph."""
    states, ids, groups = (
        graph[key] for key in ("state_ids", "hgnc_ids", "process_group")
    )
    processes = graph["process_ids"]
    query, node, role, value = (
        graph["seed_" + key] for key in ("query", "node", "role", "value")
    )
    if (
        any(
            x.ndim != 1 or len(np.unique(x)) != len(x) for x in (states, ids, processes)
        )
        or groups.shape != states.shape
        or groups.dtype.kind not in "iu"
        or np.any(groups < -1)
        or not np.isin(processes, states).all()
    ):
        raise ValueError("Invalid process graph axes")
    if (
        any(x.ndim != 1 or x.shape != query.shape for x in (node, role, value))
        or query.ndim != 1
        or any(x.dtype.kind not in "iu" for x in (query, node, role))
        or np.any((query < 0) | (query >= len(ids)))
        or np.any((node < 0) | (node >= len(states)))
        or np.any((role < 0) | (role >= 7))
        or not np.isfinite(value).all()
    ):
        raise ValueError("Invalid process intervention arrays")


def spectral(w: torch.Tensor) -> torch.Tensor:
    return torch.linalg.eigvalsh(w.T @ w)[-1].clamp_min(0).sqrt()


class DirectActivities(nn.Module):
    nodes: torch.Tensor
    roles: torch.Tensor
    values: torch.Tensor

    source: torch.Tensor | None

    def __init__(
        self,
        graph: Mapping[str, np.ndarray],
        device: torch.device,
        *,
        sources: np.ndarray | None = None,
    ) -> None:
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
        self.register_buffer(
            "source",
            None if sources is None else torch.as_tensor(sources, device=device),
            persistent=False,
        )
        shape = (7,) if sources is None else (len(PROCESS_SOURCES), 7)
        self.seed_logits = nn.Parameter(torch.zeros(shape, device=device))
        with torch.no_grad():
            self.seed_logits[..., 3:] = math.atanh(-0.1)

    @override
    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        effects = torch.cat(
            (
                -self.seed_logits[..., :2].sigmoid(),
                self.seed_logits[..., 2:3].sigmoid(),
                self.seed_logits[..., 3:].tanh(),
            ),
            dim=-1,
        )
        roles = self.roles[queries]
        effect = (
            effects[roles]
            if self.source is None
            else effects[self.source[self.nodes[queries]], roles]
        )
        value = self.values[queries] * effect
        seed = value.new_zeros(len(queries), self.n_states).scatter_add(
            1, self.nodes[queries], value
        )
        return seed.tanh()


def _process_layout(
    graph: Mapping[str, np.ndarray],
    sources: np.ndarray | None,
    fields: int,
    representation: ProcessRepresentation,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Arrange the source blocks; identity mode never merges process states."""
    nodes = np.flatnonzero(
        np.isin(graph["state_ids"], graph.get("process_ids", []))
        | (graph["process_group"] >= 0)
    )
    if representation == "identity":
        if sources is None:
            raise ValueError("Process identity requires six source fields")
        nodes = nodes[np.argsort(sources[nodes], kind="stable")]
        inverse = np.arange(len(nodes), dtype=np.int64)
        labels = sources[nodes]
    else:
        groups = graph["process_group"][nodes].copy()
        groups[groups < 0] = int(graph["process_group"].max()) + 1
        if sources is None:
            unique, inverse = np.unique(groups, return_inverse=True)
            return nodes, inverse, (len(unique),)
        # A shared group identifier cannot merge distinct source families.
        unique, inverse = np.unique(
            np.stack((sources[nodes], groups), axis=1), axis=0, return_inverse=True
        )
        inverse = inverse.reshape(-1)
        labels = unique[:, 0]
    sizes = tuple(int(n) for n in np.bincount(labels, minlength=fields))
    if len(sizes) != fields or min(sizes) == 0:
        raise ValueError("P7 requires all six source families")
    return nodes, inverse, sizes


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
        sources: np.ndarray | None = None,
        representation: ProcessRepresentation = "grouped",
        alpha: float = 0.5,
    ) -> None:
        super().__init__()
        expected = 1 if sources is None else len(PROCESS_SOURCES)
        if fields != expected or fallback != "pooled" or depth not in (0, 1, 2):
            raise ValueError("Unsupported process architecture")
        if representation not in ("grouped", "identity"):
            raise ValueError("Unknown process representation")
        if depth and representation != "identity":
            raise ValueError("Causal propagation requires distinct process identities")
        self.fields = fields
        self.routing: ProcessRouting = "fixed"
        self.n_genes = len(basis)
        self.activities_encoder = DirectActivities(graph, basis.device, sources=sources)
        self.representation = representation
        self.propagator = (
            DirectedProcessPropagation(graph, basis.device, depth=depth, alpha=alpha)
            if depth
            else None
        )
        nodes, inverse, self.sizes = _process_layout(
            graph, sources, fields, representation
        )
        for name, value in (
            ("process_nodes", nodes),
            ("pool_index", inverse),
            ("pool_count", np.bincount(inverse).astype(np.float32)),
        ):
            self.register_buffer(
                name, torch.as_tensor(value, device=basis.device), persistent=False
            )
        self.register_buffer("basis", basis.detach().clone())
        self.register_buffer(
            "field_scale", basis.new_ones(() if fields == 1 else fields)
        )
        self.U = nn.Parameter(basis.new_zeros(sum(self.sizes), rank))
        self.A = nn.Parameter(basis.new_zeros(basis.shape[1], fields * rank))

    def states(self, queries: torch.Tensor) -> torch.Tensor:
        seed = self.activities_encoder(queries)
        return seed if self.propagator is None else self.propagator(seed)

    def activities(self, queries: torch.Tensor) -> torch.Tensor:
        states = self.states(queries).index_select(1, self.process_nodes)
        pooled = (
            states
            if self.representation == "identity"
            else (
                states.new_zeros(len(states), len(self.pool_count)).index_add(
                    1, self.pool_index, states
                )
                / self.pool_count
            )
        )
        if self.fields == 1:
            return F.normalize(pooled, dim=1, eps=1e-8)
        return torch.cat(
            [F.normalize(x, dim=1, eps=1e-8) for x in pooled.split(self.sizes, 1)],
            dim=1,
        )

    def factors(self) -> torch.Tensor:
        """Return the effective per-state factors of the declared encoder."""
        return self.U

    def coefficients(self, queries: torch.Tensor) -> torch.Tensor:
        """One field has one coefficient vector; six fields concatenate their own."""
        activity = self.activities(queries)
        if self.fields == 1:
            return activity @ self.factors()
        return torch.cat(
            [
                a @ u
                for a, u in zip(
                    activity.split(self.sizes, 1),
                    self.factors().split(self.sizes, 0),
                    strict=True,
                )
            ],
            dim=1,
        )

    def gate_logits(self, query: torch.Tensor | None) -> torch.Tensor | None:
        """The fixed encoder never changes its global decoder gain allocation."""
        return None

    def gene_basis(self) -> torch.Tensor:
        loadings = self.basis @ self.A
        return loadings

    def forward_with_basis(
        self, queries: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        z = self.coefficients(queries)
        if self.fields == 1:
            raw = (z @ v.T)[..., None]
        else:
            # Equal-rank source fields use a single batched contraction.
            keys = z.reshape(len(z), self.fields, -1).transpose(0, 1)
            values = v.reshape(len(v), self.fields, -1).permute(1, 2, 0)
            raw = torch.bmm(keys, values).permute(1, 2, 0)
        rms = raw.square().mean(1, keepdim=True).clamp_min(1e-20).sqrt()
        return raw / torch.maximum(rms, self.field_scale)

    @override
    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        return self.forward_with_basis(queries, self.gene_basis())

    @torch.no_grad()
    def constrain(self) -> None:
        for w in (*self.U.split(self.sizes, 0), *self.A.chunk(self.fields, 1)):
            w.div_((spectral(w) / 1.5).clamp_min(1.0))


class SourceProgramEncoder(ProcessProgramEncoder):
    """P7: independent source pooling, role effects, rank factors and optional routing."""

    def __init__(
        self,
        graph: Mapping[str, np.ndarray],
        basis: torch.Tensor,
        rank: int = 32,
        *,
        query_width: int = 128,
        routing: ProcessRouting = "fixed",
        representation: ProcessRepresentation = "grouped",
        depth: int = 0,
        alpha: float = 0.5,
    ) -> None:
        if rank != 32 or basis.shape[1] < rank or query_width < 1:
            raise ValueError("P7 requires rank 32 and a valid retrieval query width")
        validate_process_graph(graph)
        if (representation == "identity" or depth) and routing != "fixed":
            raise ValueError("Identity and causal propagation require fixed routing")
        super().__init__(
            graph,
            basis,
            rank,
            fields=len(PROCESS_SOURCES),
            sources=process_sources(graph),
            representation=representation,
            depth=depth,
            alpha=alpha,
        )
        self.routing = routing
        self.gate: nn.Sequential | None = None
        if routing != "fixed":
            self.gate = nn.Sequential(
                nn.LayerNorm(query_width),
                nn.Linear(query_width, 32),
                nn.SiLU(),
                nn.Linear(32, self.fields),
            ).to(basis.device)
            last = cast(nn.Linear, self.gate[-1])
            nn.init.zeros_(last.weight)
            # The historical replay alone retains the saturating one-sided gate.
            nn.init.constant_(
                last.bias, math.log(9.0) if routing == "historical_sigmoid" else 0.0
            )

    @override
    def gate_logits(self, query: torch.Tensor | None) -> torch.Tensor | None:
        if self.gate is None:
            return None
        if query is None:
            raise ValueError("Adaptive process routing requires the retrieval query")
        return self.gate(query)


def program_encoder(
    graph: Mapping[str, np.ndarray],
    basis: torch.Tensor,
    rank: int,
    architecture: ModelConfig,
    *,
    query_width: int,
    depth: int = 0,
) -> ProcessProgramEncoder:
    """Construct the declared process readout, never infer it from saved weights."""
    architecture.validate(rank, depth)
    if architecture.go_prototype:
        from .go_prototypes import GOPrototypeEncoder

        return GOPrototypeEncoder(graph, basis, rank, query_width=query_width)
    if architecture.program_fields == len(PROCESS_SOURCES):
        return SourceProgramEncoder(
            graph,
            basis,
            rank,
            query_width=query_width,
            routing=architecture.program_routing,
            representation=architecture.process_representation,
            depth=depth,
            alpha=architecture.propagation_alpha,
        )
    return ProcessProgramEncoder(
        graph, basis, rank, fallback=architecture.process_fallback
    )
