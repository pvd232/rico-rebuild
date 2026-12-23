"""Run the P7 regulatory query encoder on fixed-capacity CUDA packs."""

from dataclasses import dataclass, field
from typing import cast

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from resident_graph import EdgeTable, donor_proxy, encode_padded, padded_topology
from rico.domain.mil.graph_encoder import (
    RegulatoryGraphEncoder,
    apply_relation_attention,
)
from rico.domain.mil.graph_neighborhoods import RegulatoryNeighborhoods
from rico.domain.mil.tensors import PackedEdges
from rico.domain.typed_regulatory_response_graph import TypedRegulatoryLayer


@dataclass(frozen=True)
class ResidentQuery:
    """Use original trainable relation operators with padded resident packing."""

    core: RegulatoryGraphEncoder
    episodes: RegulatoryNeighborhoods
    capacities: tuple[int, int, int, int]
    relation_mask: Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        mask = torch.tensor(self.core.active, device=self.episodes.values.device, dtype=torch.bool)
        object.__setattr__(self, "relation_mask", mask)

    def run(
        self, features: Tensor, roots: Tensor, similarity: Tensor, hidden: Tensor | None = None,
    ) -> Tensor:
        ep = self.episodes
        encoded, gates = self.core.all_evidence()
        if hidden is None:
            hidden = torch.zeros(similarity.shape[1], dtype=torch.bool, device=similarity.device)
        torch.ops.aten._assert_async.msg(
            roots.sort().values.diff().ne(0).all(), "Resident query roots must be distinct",
        )
        top = similarity.masked_fill(hidden[None, :], -torch.inf).topk(17, dim=1)

        def table(layer: int) -> EdgeTable:
            arrays, pointer = ep.edge_tables[layer]
            src, dst, prior, pair, relation = arrays
            return EdgeTable(
                pointer, src, dst, prior, pair, relation,
                self.capacities[layer + 2], ep.active_relations[layer],
            )

        layers = (table(0), table(1))
        def attention(
            layer: int,
            source: Tensor,
            target: Tensor,
            edge: dict[str, Tensor | int | tuple[bool, ...]],
            gene_target: Tensor,
        ) -> Tensor:
            packed = cast(PackedEdges, edge.copy())
            packed["present"] = packed["present"] & self.relation_mask[None]
            return apply_relation_attention(
                cast(TypedRegulatoryLayer, self.core.layers[layer]),
                source, target, packed, gates, self.core.eta, gene_target, None,
            )

        def encode(block: Tensor) -> Tensor:
            packed = padded_topology(
                block, *ep.node_table, *ep.first_table, ep.root_table, layers,
                self.capacities[0], self.capacities[1],
            )
            nodes = packed["nodes"]
            genes = packed["valid"] & (nodes < ep.gene_count)
            query_rows = ep.row[block]
            seed = donor_proxy(
                nodes, packed["owners"], query_rows, ep.row[:ep.gene_count],
                ep.values, top.values, top.indices, genes, hidden,
            )
            loc = nodes.clamp(0, ep.gene_count - 1)
            row = ep.row[loc]
            own = query_rows[packed["owners"]]
            observed = (row >= 0) & (row != own) & ~hidden[row.clamp_min(0)]
            text = ep.text[loc] * (genes & ~observed)[:, None]
            seed = seed + self.core.text_projection(text)
            return encode_padded(packed, seed, encoded, ep.gene_count, attention)

        if torch.is_grad_enabled():
            responses = [
                checkpoint(encode, block, use_reentrant=False, preserve_rng_state=False)
                for block in roots.split(64)
            ]
        else:
            responses = [encode(block) for block in roots.split(64)]
        body = self.core.student.body
        hidden_state = body[0](features) + self.core.graph_input(torch.cat(responses))
        for layer in body[1:]:
            hidden_state = layer(hidden_state)
        return self.core.student.project(hidden_state)


def proxy_similarity(
    projection: Tensor, roots: Tensor, fit_roots: Tensor, gene_count: int,
) -> Tensor:
    """Recompute trainable graph donor similarities from current FIT statistics."""
    all_rows = projection.new_zeros((gene_count, projection.shape[1])).index_copy(0, roots, projection)
    fit = all_rows[fit_roots]
    normalized = F.normalize(
        (all_rows - fit.mean(0)) / fit.std(0, unbiased=False).clamp_min(1e-6),
        dim=1,
    )
    return normalized @ normalized[fit_roots].T
