"""Gene-centered graph neighborhoods, donor seeds, and relation edges."""

from __future__ import annotations

import numpy as np
import torch

from rico.domain.regulatory_response_graph import RELATIONS, RegulatoryEpisodes


def pack_relation_edges(edges, source_count, target_count):
    """Relation-major edge order preserves every original segmented sum."""
    device = edges[0][0].device
    relation = torch.cat([torch.full_like(e[0], r) for r, e in enumerate(edges)])
    src, dst, prior, pair = (torch.cat([e[k] for e in edges]) for k in range(4))
    present = torch.zeros(
        (len(RELATIONS) * target_count,), dtype=torch.bool, device=device
    )
    present[relation * target_count + dst] = True
    return dict(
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


class RegulatoryNeighborhoods(RegulatoryEpisodes):
    """CSR tables for arbitrary root batches and reusable full-split packs."""

    def __init__(self, episode: RegulatoryEpisodes, chunk: int) -> None:
        self.original = episode.original
        self.base = episode.base
        self.assets = episode.assets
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

        def upload(parts):
            lengths = np.asarray([len(x) for x in parts], np.int64)
            offsets = np.r_[0, lengths.cumsum()]
            return (
                torch.as_tensor(np.concatenate(parts), device=device),
                torch.as_tensor(offsets, device=device),
            )

        self.node_table = upload([p["nodes"] for p in self.plans])
        self.first_table = upload([p["first"] for p in self.plans])
        self.root_table = torch.tensor([p["root"] for p in self.plans], device=device)
        self.edge_tables = []
        self.active_relations = []
        for layer in range(2):
            parts = [
                [
                    np.concatenate([p["edges"][layer][r][k] for r in range(12)])
                    for p in self.plans
                ]
                for k in range(4)
            ]
            relations = [
                np.concatenate(
                    [
                        np.full(len(p["edges"][layer][r][0]), r, np.int64)
                        for r in range(12)
                    ]
                )
                for p in self.plans
            ]
            arrays = [upload(p) for p in parts + [relations]]
            self.edge_tables.append((tuple(x[0] for x in arrays), arrays[0][1]))
            self.active_relations.append(
                tuple(
                    any(len(p["edges"][layer][r][0]) for p in self.plans)
                    for r in range(12)
                )
            )
        self.fixed_descriptors = {}
        # Build with the independent reference compiler once, before training.
        for split, roots in self.roots.items():
            packs = []
            for start in range(0, len(roots), chunk):
                pack = RegulatoryEpisodes.prepare(self, roots[start : start + chunk])
                pack["packed_edges"] = [
                    pack_relation_edges(
                        es,
                        len(pack["nodes"]) if k == 0 else len(pack["first"]),
                        len(pack["first"]) if k == 0 else len(pack["root_first"]),
                    )
                    for k, es in enumerate(pack["edges"])
                ]
                packs.append(pack)
            self.fixed_descriptors[split] = dict(
                roots=roots, hidden=None, values=None, packs=packs, pack_chunk=chunk
            )
        self.cache.clear()  # packs are owned by descriptors; no CPU tuple lookups in forward

    @staticmethod
    def gather_rows(table, roots):
        """Ragged CUDA gather. Shape discovery may sync; values never leave CUDA."""
        _, pointer = table
        length = pointer[roots + 1] - pointer[roots]
        starts = length.cumsum(0) - length
        owner = torch.repeat_interleave(
            torch.arange(len(roots), device=roots.device), length
        )
        local = torch.arange(len(owner), device=roots.device) - starts[owner]
        return pointer[roots][owner] + local, owner, starts

    @torch.no_grad()
    def prepare(self, roots, hidden=None, values=None):
        values = self.values if values is None else values
        ni, owner, node_offset = self.gather_rows(self.node_table, roots)
        nodes = self.node_table[0][ni]
        fi, first_owner, first_offset = self.gather_rows(self.first_table, roots)
        first = self.first_table[0][fi] + node_offset[first_owner]
        root_first = self.root_table[roots] + first_offset
        layers = []
        for layer, (arrays, pointer) in enumerate(self.edge_tables):
            ei, eo, _ = self.gather_rows((arrays[0], pointer), roots)
            src, dst, prior, pair, relation = (a[ei] for a in arrays)
            src = src + (node_offset if layer == 0 else first_offset)[eo]
            dst = dst + first_offset[eo] if layer == 0 else eo
            count = len(first) if layer == 0 else len(roots)
            present = torch.zeros(12 * count, dtype=torch.bool, device=roots.device)
            present[relation * count + dst] = True
            layers.append(
                dict(
                    src=src,
                    dst=dst,
                    pair=pair,
                    relation=relation,
                    prior=prior,
                    log_prior=prior.log(),
                    present=present.reshape(12, count).T,
                    source_count=len(nodes) if layer == 0 else len(first),
                    target_count=count,
                    active=self.active_relations[layer],
                )
            )

        gp = torch.nonzero(nodes < self.gene_count).flatten()
        gn = nodes[gp]
        qr = self.row[roots][owner[gp]]
        top = (
            self.ordinary_top
            if hidden is None
            else self.similarity.masked_fill(hidden[None], -torch.inf).topk(17, dim=-1)
        )
        candidates, scores = top.indices[gn], top.values[gn]
        valid = (candidates != qr[:, None]) | (qr[:, None] < 0)
        position = torch.arange(17, device=roots.device).expand_as(candidates)
        select = (
            position.masked_fill(~valid, 18)
            .topk(16, largest=False, sorted=True)
            .indices
        )
        donors, logits = candidates.gather(1, select), scores.gather(1, select)
        torch._assert_async(
            torch.isfinite(logits).all(), "Insufficient eligible donors"
        )
        proxy = ((logits / 0.18).softmax(-1)[..., None] * values[donors]).sum(1)
        row = self.row[gn]
        observed = (row >= 0) & (row != qr)
        if hidden is not None:
            observed &= ~hidden[row.clamp_min(0)]
        seed = values.new_zeros((len(nodes), 64))
        text = torch.zeros_like(seed)
        seed[gp] = torch.where(observed[:, None], values[row.clamp_min(0)], proxy)
        text[gp] = self.text[gn] * (~observed)[:, None]
        rp = torch.nonzero(nodes >= self.gene_count).flatten()
        return dict(
            seed=seed,
            text=text,
            nodes=nodes,
            owner=owner,
            first=first,
            root_first=root_first,
            packed_edges=layers,
            region_positions=rp,
        )

    def reference_fields(self, pack):
        """Materialize reference-only views for the sparse attribution probes."""
        if "edges" not in pack:
            pack["edges"] = [
                [
                    tuple(
                        e[k][e["relation"] == r]
                        for k in ("src", "dst", "prior", "pair")
                    )
                    for r in range(12)
                ]
                for e in pack["packed_edges"]
            ]
        if "unique_regions" not in pack:
            pack["unique_regions"], pack["inverse_regions"] = torch.unique(
                pack["nodes"][pack["region_positions"]] - self.gene_count,
                return_inverse=True,
            )
        return pack
