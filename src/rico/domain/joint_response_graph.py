"""Joint relation-aware response graph; exact query-specific two-hop computation.

No legacy graph output is added. Inputs and donor exclusion reproduce the saved
response64 / GenePT64 / Family64-KNN16 contract. Relation operators share the
node states at each layer. Fixed FIT response values remain inference assets.
"""

from __future__ import annotations

import hashlib
import math
from abc import abstractmethod
from typing import override

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from rico.domain.mil.query import QueryBackbone
from rico.domain.mil.tensors import Edge, EpisodeCompiler, GraphDescriptor, GraphPack

RELATIONS = (
    "interaction",
    "activation_up",
    "activation_down",
    "repression_up",
    "repression_down",
    "unsigned_up",
    "unsigned_down",
    "depmap",
)


def named_seed(seed: int, name: str) -> int:
    return (
        seed + int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
    ) % (2**31)


def incoming_softmax(
    score: torch.Tensor, destination: torch.Tensor, count: int
) -> torch.Tensor:
    index = destination[:, None].expand_as(score)
    maximum = score.new_full((count, score.shape[1]), -torch.inf)
    maximum.scatter_reduce_(0, index, score.detach(), reduce="amax", include_self=True)
    value = (score - maximum.index_select(0, destination)).exp()
    denominator = value.new_zeros(maximum.shape).index_add(0, destination, value)
    return value / denominator.index_select(0, destination).clamp_min(1e-30)


class RelationAttention(nn.Module):
    def __init__(self, seed: int, name: str) -> None:
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed, name))
            self.value = nn.Linear(64, 64, bias=False)
            self.source = nn.Linear(64, 64, bias=False)
            self.target = nn.Linear(64, 64, bias=False)
            self.attention = nn.Parameter(torch.randn(2, 32) * (0.01 / math.sqrt(32)))
            nn.init.eye_(self.value.weight)
            nn.init.eye_(self.source.weight)
            nn.init.eye_(self.target.weight)

    @override
    def forward(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        edge: Edge,
        support: torch.Tensor | None,
        eta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        src, dst, prior, pair = edge
        count = len(target)
        if not len(src):
            return (
                target.new_zeros((count, 64)),
                torch.zeros(count, dtype=torch.bool, device=target.device),
                None,
            )
        q = self.target(target).reshape(-1, 2, 32)
        k = self.source(source).reshape(-1, 2, 32)
        v = self.value(source).reshape(-1, 2, 32)
        score = (F.leaky_relu(k[src] + q[dst], 0.2) * self.attention).sum(
            -1
        ) + prior.log()[:, None]
        alpha = incoming_softmax(score, dst, count)
        # Preserve AG's existing amplitude modulation, including singleton edges.
        # Normalizing this factor inside softmax would erase singleton evidence.
        multiplier = (
            1 + eta * support[pair.clamp_min(0)] * (pair >= 0)
            if support is not None
            else torch.ones_like(prior)
        )
        weighted = alpha * multiplier[:, None]
        edge_message = weighted[..., None] * v[src]
        result = (
            v.new_zeros((count, 2, 32))
            .index_add(0, dst, edge_message)
            .reshape(count, 64)
        )
        present = torch.zeros(count, dtype=torch.bool, device=target.device)
        present[dst] = True
        return (
            result,
            present,
            dict(
                attention=alpha,
                multiplier=multiplier,
                logits=score,
                edge_message=edge_message,
            ),
        )


class JointLayer(nn.Module):
    def __init__(self, seed: int, layer: int) -> None:
        super().__init__()
        self.messages = nn.ModuleDict(
            {r: RelationAttention(seed, f"layer{layer}/{r}") for r in RELATIONS}
        )
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed, f"layer{layer}/combination"))
            self.self_projection = nn.Linear(64, 64, bias=False)
            nn.init.eye_(self.self_projection.weight)
            self.gate = nn.Parameter(torch.randn(8, 128) * (0.001 / math.sqrt(128)))
            self.mix_logit = nn.Parameter(torch.tensor(math.log(0.38 / 0.62)))


class JointResponseCore(nn.Module):
    layers: nn.ModuleList

    def __init__(
        self,
        base: QueryBackbone,
        episode: EpisodeCompiler,
        seed: int,
        arm: str,
        chunk: int = 32,
    ) -> None:
        super().__init__()
        self.layout = base.layout
        self.student = base.student
        self.graph_input = base.graph_input
        self.text_projection = base.text_projection
        self.episode = episode
        self.chunk = chunk
        self.active = [True] * 12

        self.eta = nn.Parameter(
            base.graph_input.weight.new_ones(()), requires_grad=False
        )
        self.capture_remaining = 0
        self.records = []
        self.watch = []

    @abstractmethod
    def one(self, pack: GraphPack, capture: bool = False) -> torch.Tensor:
        raise NotImplementedError

    def graph_parameters(self) -> list[torch.Tensor]:
        return [self.graph_input.weight, self.text_projection.weight] + [
            p for p in self.layers.parameters() if p.requires_grad
        ]

    @override
    def forward(self, identity: torch.Tensor, graph: GraphDescriptor) -> torch.Tensor:
        results = []
        for start in range(0, len(identity), self.chunk):
            pack = self.episode.prepare(
                graph["roots"][start : start + self.chunk],
                graph.get("hidden"),
                graph.get("values"),
            )
            capture = self.capture_remaining > 0
            if capture:
                self.capture_remaining -= 1
            if torch.is_grad_enabled() and not capture:
                results.append(
                    checkpoint(
                        self.one,
                        pack,
                        False,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                )
            else:
                results.append(self.one(pack, capture))
        graph_value = torch.cat(results)
        # Keep the original student matmul batch shape and normalization path.
        hidden = self.student.body[0](identity) + self.graph_input(graph_value)
        for layer in list(self.student.body)[1:]:
            hidden = layer(hidden)
        return self.student.project(hidden)

    @torch.no_grad()
    def constrain(self) -> None:
        self.eta.clamp_(min=0)
