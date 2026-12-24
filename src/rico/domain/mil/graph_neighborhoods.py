"""Gene-centered graph neighborhoods, donor seeds, and relation edges."""

from __future__ import annotations

from typing import override

import numpy as np
import torch

from rico.domain.regulatory_response_graph import (
    RELATIONS,
    RegulatoryEpisodes,
    proxy_responses,
)

from .tensors import Edge, GraphDescriptor, GraphPack, PackedEdges, TensorTable


def pack_relation_edges(
    edges: list[Edge], source_count: int, target_count: int
) -> PackedEdges:
    """Relation-major edge order preserves every original segmented sum."""
    device = edges[0][0].device
    relation = torch.cat([torch.full_like(e[0], r) for r, e in enumerate(edges)])
    src, dst, prior, pair = (torch.cat([e[k] for e in edges]) for k in range(4))
    present = torch.zeros(
        (len(RELATIONS) * target_count,), dtype=torch.bool, device=device
    )
    present[relation * target_count + dst] = True
    return PackedEdges(
        src=src,
        dst=dst,
        relation=relation,
        prior=prior,
        log_prior=prior.log(),
        pair=pair,
        present=present.reshape(len(RELATIONS), target_count).T,
        source_count=source_count,
        target_count=target_count,
        active=tuple(bool(len(e[0])) for e in edges),
    )


def _upload(parts: list[np.ndarray], device: torch.device) -> TensorTable:
    """Pack ragged rows with offsets for lookup by perturbed gene."""
    lengths = np.asarray([len(x) for x in parts], np.int64)
    offsets = np.r_[0, lengths.cumsum()]
    return (
        torch.as_tensor(np.concatenate(parts), device=device),
        torch.as_tensor(offsets, device=device),
    )


class RegulatoryNeighborhoods(RegulatoryEpisodes):
    node_table: TensorTable
    first_table: TensorTable
    root_table: torch.Tensor
    edge_tables: list[tuple[tuple[torch.Tensor, ...], torch.Tensor]]
    active_relations: list[tuple[bool, ...]]
    fixed_descriptors: dict[str, GraphDescriptor]

    """CSR tables for arbitrary root batches and reusable full-split packs."""

    def __init__(self, episode: RegulatoryEpisodes, chunk: int) -> None:
        self.n = episode.n
        self.row = episode.row
        self.values = episode.values
        self.similarity = episode.similarity
        self.roots = episode.roots
        self.text = episode.text
        self.ordinary_top = episode.ordinary_top
        self.regulatory = episode.regulatory
        self.gene_count = episode.gene_count
        self.region_count = episode.region_count
        self.adjacency = episode.adjacency
        self.plans = episode.plans
        self.cache = {}
        device = self.values.device

        self.node_table = _upload([p["nodes"] for p in self.plans], device)
        self.first_table = _upload([p["first"] for p in self.plans], device)
        self.root_table = torch.tensor([p["root"] for p in self.plans], device=device)
        self.edge_tables = []
        self.active_relations = []
        for layer in range(2):
            parts = [
                [
                    np.concatenate(
                        [p["edges"][layer][r][k] for r in range(len(RELATIONS))]
                    )
                    for p in self.plans
                ]
                for k in range(4)
            ]
            relations = [
                np.concatenate(
                    [
                        np.full(len(p["edges"][layer][r][0]), r, np.int64)
                        for r in range(len(RELATIONS))
                    ]
                )
                for p in self.plans
            ]
            arrays = [_upload(p, device) for p in parts + [relations]]
            self.edge_tables.append((tuple(x[0] for x in arrays), arrays[0][1]))
            self.active_relations.append(
                tuple(
                    any(len(p["edges"][layer][r][0]) for p in self.plans)
                    for r in range(len(RELATIONS))
                )
            )
        self.fixed_descriptors: dict[str, GraphDescriptor] = {}
        # Build with the independent reference compiler once, before training.
        for split, roots in self.roots.items():
            packs = []
            for start in range(0, len(roots), chunk):
                pack = RegulatoryEpisodes.prepare(self, roots[start : start + chunk])
                reference_edges = pack.get("edges")
                if reference_edges is None:
                    raise ValueError("Reference compiler did not emit relation edges")
                pack["packed_edges"] = [
                    pack_relation_edges(
                        es,
                        len(pack["nodes"]) if k == 0 else len(pack["first"]),
                        len(pack["first"]) if k == 0 else len(pack["root_first"]),
                    )
                    for k, es in enumerate(reference_edges)
                ]
                packs.append(pack)
            self.fixed_descriptors[split] = GraphDescriptor(
                roots=roots, hidden=None, values=None, packs=packs, pack_chunk=chunk
            )
        self.cache.clear()  # packs are owned by descriptors; no CPU tuple lookups in forward

    @staticmethod
    def gather_rows(
        table: TensorTable, roots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Ragged CUDA gather. Shape discovery may sync; values never leave CUDA."""
        _, pointer = table
        length = pointer[roots + 1] - pointer[roots]
        starts = length.cumsum(0) - length
        owner = torch.repeat_interleave(
            torch.arange(len(roots), device=roots.device), length
        )
        local = torch.arange(len(owner), device=roots.device) - starts[owner]
        return pointer[roots][owner] + local, owner, starts

    @override
    def prepare(
        self,
        roots: torch.Tensor,
        hidden: torch.Tensor | None = None,
        values: torch.Tensor | None = None,
    ) -> GraphPack:
        return self._prepare(roots, hidden, values, dynamic=False)

    def prepare_dynamic(
        self,
        roots: torch.Tensor,
        hidden: torch.Tensor | None = None,
        values: torch.Tensor | None = None,
    ) -> GraphPack:
        """Pack only observed seeds; live differentiable reweighting supplies the rest."""
        return self._prepare(roots, hidden, values, dynamic=True)

    @torch.no_grad()
    def _prepare(
        self,
        roots: torch.Tensor,
        hidden: torch.Tensor | None,
        values: torch.Tensor | None,
        *,
        dynamic: bool,
    ) -> GraphPack:
        values = self.values if values is None else values
        ni, owner, node_offset = self.gather_rows(self.node_table, roots)
        nodes = self.node_table[0][ni]
        fi, first_owner, first_offset = self.gather_rows(self.first_table, roots)
        first = self.first_table[0][fi] + node_offset[first_owner]
        root_first = self.root_table[roots] + first_offset
        layers: list[PackedEdges] = []
        for layer, (arrays, pointer) in enumerate(self.edge_tables):
            ei, eo, _ = self.gather_rows((arrays[0], pointer), roots)
            src, dst, prior, pair, relation = (a[ei] for a in arrays)
            src = src + (node_offset if layer == 0 else first_offset)[eo]
            dst = dst + first_offset[eo] if layer == 0 else eo
            count = len(first) if layer == 0 else len(roots)
            present = torch.zeros(
                len(RELATIONS) * count, dtype=torch.bool, device=roots.device
            )
            present[relation * count + dst] = True
            layers.append(
                PackedEdges(
                    src=src,
                    dst=dst,
                    pair=pair,
                    relation=relation,
                    prior=prior,
                    log_prior=prior.log(),
                    present=present.reshape(len(RELATIONS), count).T,
                    source_count=len(nodes) if layer == 0 else len(first),
                    target_count=count,
                    active=self.active_relations[layer],
                )
            )

        gp = torch.nonzero(nodes < self.gene_count).flatten()
        gn = nodes[gp]
        qr = self.row[roots][owner[gp]]
        proxy = (
            0.0
            if dynamic
            else proxy_responses(
                self.ranked_responses(hidden), gn, qr, values, self.proxy
            )
        )
        row = self.row[gn]
        observed = (row >= 0) & (row != qr)
        if hidden is not None:
            observed &= ~hidden[row.clamp_min(0)]
        seed = values.new_zeros((len(nodes), 64))
        text = torch.zeros_like(seed)
        seed[gp] = torch.where(observed[:, None], values[row.clamp_min(0)], proxy)
        text[gp] = self.text[gn] * (~observed)[:, None]
        rp = torch.nonzero(nodes >= self.gene_count).flatten()
        return GraphPack(
            seed=seed,
            text=text,
            nodes=nodes,
            owner=owner,
            first=first,
            root_first=root_first,
            packed_edges=layers,
            region_positions=rp,
        )

    @override
    def reference_fields(self, pack: GraphPack) -> GraphPack:
        """Materialize reference-only views for the sparse attribution probes."""
        if "edges" not in pack:
            packed = pack.get("packed_edges")
            if packed is None:
                raise ValueError("Graph pack has neither packed nor reference edges")
            pack["edges"] = [
                [
                    (
                        e["src"][e["relation"] == r],
                        e["dst"][e["relation"] == r],
                        e["prior"][e["relation"] == r],
                        e["pair"][e["relation"] == r],
                    )
                    for r in range(len(RELATIONS))
                ]
                for e in packed
            ]
        if "unique_regions" not in pack:
            pack["unique_regions"], pack["inverse_regions"] = torch.unique(
                pack["nodes"][pack["region_positions"]] - self.gene_count,
                return_inverse=True,
            )
        return pack
