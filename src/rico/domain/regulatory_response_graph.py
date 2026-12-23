"""Gene/region heterogeneous response graph with exact query response exclusion.

Region latents are evidence embeddings, never measured perturbation responses.
Occupancy and cis links have separately learned reverse computational relations.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import torch

from rico.domain.joint_response_graph import (
    RELATIONS as GENE_RELATIONS,
)
from rico.domain.mil.config import ResponseProxy
from rico.domain.mil.tensors import (
    ArrayEdge,
    Edge,
    GraphDescriptor,
    GraphPack,
    GraphPlan,
    RegulatoryAssets,
)


class GeneGraphInputs(Protocol):
    n: int
    row: torch.Tensor
    values: torch.Tensor
    similarity: torch.Tensor
    roots: dict[str, torch.Tensor]
    text: torch.Tensor
    ordinary_top: torch.return_types.topk
    adjacency: list[list[ArrayEdge]]


RELATIONS = GENE_RELATIONS + (
    "occupancy_to_region",
    "region_to_regulator",
    "region_to_gene",
    "gene_to_region",
)


def proxy_responses(
    ranking: torch.return_types.topk,
    genes: torch.Tensor,
    query_rows: torch.Tensor,
    values: torch.Tensor,
    policy: ResponseProxy,
) -> torch.Tensor:
    """Estimate each gene's response without using the query's own FIT measurement.

    The ranking already masks withheld measurements with negative infinity.
    A negative query row denotes a perturbation outside FIT.
    """
    candidates = ranking.indices[genes]
    scores = ranking.values[genes]
    positions = torch.arange(policy.candidates, device=genes.device).expand_as(
        candidates
    )
    selected = (
        positions.masked_fill(candidates == query_rows[:, None], policy.candidates)
        .topk(policy.neighbors, largest=False, sorted=True)
        .indices
    )
    rows = candidates.gather(1, selected)
    logits = scores.gather(1, selected)
    torch.ops.aten._assert_async.msg(
        torch.isfinite(logits).all(),
        "Insufficient eligible FIT responses for graph proxy",
    )
    return ((logits / policy.temperature).softmax(-1)[..., None] * values[rows]).sum(1)


def _empty_edges() -> ArrayEdge:
    """An absent relation has no source genes, weights or assay rows."""
    return np.empty(0, np.int64), np.empty(0, np.float32), np.empty(0, np.int64)


def _join_rows(parts: list[np.ndarray], device: torch.device) -> torch.Tensor:
    """Join per-query graph rows on the device holding the response values."""
    return torch.from_numpy(np.concatenate(parts)).to(device)


class RegulatoryEpisodes:
    """Gene and region neighborhoods for each perturbed gene."""

    proxy = ResponseProxy()

    def ranked_responses(self, hidden: torch.Tensor | None) -> torch.return_types.topk:
        """Reuse full FIT rankings only when every FIT measurement is available."""
        if hidden is None:
            return self.ordinary_top
        return self.similarity.masked_fill(hidden[None], -torch.inf).topk(
            self.proxy.candidates, dim=-1
        )

    def __init__(self, original: GeneGraphInputs, assets: RegulatoryAssets) -> None:
        self.n = original.n
        self.row = original.row
        self.values = original.values
        self.similarity = original.similarity
        self.roots = original.roots
        self.text = original.text
        self.ordinary_top = original.ordinary_top
        self.regulatory = assets
        self.gene_count = len(self.row)
        self.region_count = len(assets["profiles"])

        self.adjacency = [
            list(v) + [_empty_edges() for _ in RELATIONS[len(GENE_RELATIONS) :]]
            for v in original.adjacency
        ]
        self.adjacency.extend(
            [[_empty_edges() for _ in RELATIONS] for _ in range(self.region_count)]
        )
        # Edge feature indices live in one common table; gene-only relations use -1.
        buffers = {r: [] for r in range(len(GENE_RELATIONS), len(RELATIONS))}
        for i, (gene, region) in enumerate(
            zip(assets["occupancy_gene"], assets["occupancy_region"])
        ):
            rid = self.gene_count + int(region)
            gene = int(gene)
            buffers[RELATIONS.index("occupancy_to_region")].append((gene, rid, i))
            buffers[RELATIONS.index("region_to_regulator")].append((rid, gene, i))
        offset = len(assets["occupancy_gene"])
        for i, (gene, region) in enumerate(
            zip(assets["edge_genes"], assets["edge_regions"])
        ):
            rid = self.gene_count + int(region)
            gene = int(gene)
            buffers[RELATIONS.index("region_to_gene")].append((rid, gene, offset + i))
            buffers[RELATIONS.index("gene_to_region")].append((gene, rid, offset + i))
        for relation, rows in buffers.items():
            by_destination = {}
            for src, dst, pair in rows:
                by_destination.setdefault(dst, []).append((src, pair))
            for dst, edges in by_destination.items():
                nodes, pairs = map(np.asarray, zip(*edges))
                self.adjacency[dst][relation] = (
                    nodes.astype(np.int64),
                    np.full(len(edges), 1 / len(edges), np.float32),
                    pairs.astype(np.int64),
                )
        self.plans = [self._plan(root) for root in range(self.gene_count)]
        self.cache: dict[tuple[int, ...], GraphPack] = {}

    def _plan(self, root: int) -> GraphPlan:
        first = sorted(
            {root}.union(*(set(e[0].tolist()) for e in self.adjacency[root]))
        )
        leaves = sorted(
            set(first).union(
                *(set(e[0].tolist()) for v in first for e in self.adjacency[v])
            )
        )
        leaf_lookup = {v: i for i, v in enumerate(leaves)}
        first_lookup = {v: i for i, v in enumerate(first)}
        edge1 = []
        edge2 = []
        for relation in range(len(RELATIONS)):
            es = []
            ed = []
            ew = []
            ea = []
            for dst, node in enumerate(first):
                src, weight, pair = self.adjacency[node][relation]
                es.extend(leaf_lookup[int(v)] for v in src)
                ed.extend([dst] * len(src))
                ew.extend(weight)
                ea.extend(pair)
            edge1.append(
                (
                    np.asarray(es, np.int64),
                    np.asarray(ed, np.int64),
                    np.asarray(ew, np.float32),
                    np.asarray(ea, np.int64),
                )
            )
            src, weight, pair = self.adjacency[root][relation]
            edge2.append(
                (
                    np.array([first_lookup[int(v)] for v in src], np.int64),
                    np.zeros(len(src), np.int64),
                    weight,
                    pair,
                )
            )
        return GraphPlan(
            nodes=np.array(leaves, np.int64),
            first=np.array([leaf_lookup[v] for v in first], np.int64),
            root=first_lookup[root],
            edges=(edge1, edge2),
        )

    def descriptor(
        self,
        roots: torch.Tensor,
        hidden: torch.Tensor | None = None,
        values: torch.Tensor | None = None,
    ) -> GraphDescriptor:
        return GraphDescriptor(roots=roots, hidden=hidden, values=values)

    def build(
        self,
        idx: torch.Tensor,
        hidden: torch.Tensor | None = None,
        values: torch.Tensor | None = None,
    ) -> GraphDescriptor:
        return self.descriptor(self.roots["fit"][idx], hidden, values)

    @torch.no_grad()
    def prepare(
        self,
        roots: torch.Tensor,
        hidden: torch.Tensor | None = None,
        values: torch.Tensor | None = None,
    ) -> GraphPack:
        key = tuple(roots.detach().cpu().tolist())
        if hidden is None and values is None and key in self.cache:
            return self.cache[key]
        device = roots.device
        plans = [self.plans[v] for v in key]
        node_off = np.r_[0, np.cumsum([len(p["nodes"]) for p in plans])]
        first_off = np.r_[0, np.cumsum([len(p["first"]) for p in plans])]

        nodes = _join_rows([p["nodes"] for p in plans], device)
        owner = _join_rows(
            [np.full(len(p["nodes"]), i, np.int64) for i, p in enumerate(plans)], device
        )
        first = _join_rows(
            [p["first"] + node_off[i] for i, p in enumerate(plans)], device
        )
        root_first = torch.tensor(
            [p["root"] + first_off[i] for i, p in enumerate(plans)], device=device
        )
        layers: list[list[Edge]] = []
        for layer in (0, 1):
            rels: list[Edge] = []
            source_off = node_off if layer == 0 else first_off
            dest_off = first_off if layer == 0 else np.arange(len(plans))
            for relation in range(len(RELATIONS)):
                fields = [
                    _join_rows(
                        [
                            p["edges"][layer][relation][k]
                            + (
                                source_off[i]
                                if k == 0
                                else dest_off[i]
                                if k == 1
                                else 0
                            )
                            for i, p in enumerate(plans)
                        ],
                        device,
                    )
                    for k in range(4)
                ]
                rels.append((fields[0], fields[1], fields[2], fields[3]))
            layers.append(rels)
        values = self.values if values is None else values
        top = self.ranked_responses(hidden)
        gene_positions = torch.nonzero(nodes < self.gene_count).flatten()
        gnodes = nodes[gene_positions]
        query_row = self.row[roots][owner[gene_positions]]
        seed_parts = []
        obs_parts = []
        for start in range(0, len(gnodes), 4096):
            ns = gnodes[start : start + 4096]
            qr = query_row[start : start + 4096]
            proxy = proxy_responses(top, ns, qr, values, self.proxy)
            row = self.row[ns]
            observed = (row >= 0) & (row != qr)
            if hidden is not None:
                observed &= ~hidden[row.clamp_min(0)]
            seed_parts.append(
                torch.where(observed[:, None], values[row.clamp_min(0)], proxy)
            )
            obs_parts.append(observed)
        observed = torch.cat(obs_parts)
        seed = values.new_zeros((len(nodes), 64))
        text = torch.zeros_like(seed)
        seed[gene_positions] = torch.cat(seed_parts)
        text[gene_positions] = self.text[gnodes] * (~observed)[:, None]
        region_positions = torch.nonzero(nodes >= self.gene_count).flatten()
        unique_regions, inverse_regions = torch.unique(
            nodes[region_positions] - self.gene_count, return_inverse=True
        )
        result = GraphPack(
            seed=seed,
            text=text,
            nodes=nodes,
            owner=owner,
            first=first,
            root_first=root_first,
            edges=layers,
            region_positions=region_positions,
            unique_regions=unique_regions,
            inverse_regions=inverse_regions,
        )
        # Cache the repeated ordinary LOO packs; withheld packs are never cached.
        if hidden is None and values is self.values:
            self.cache[key] = result
        return result

    def reference_fields(self, pack: GraphPack) -> GraphPack:
        """The independent compiler already emits the reference region and edge views."""
        return pack
