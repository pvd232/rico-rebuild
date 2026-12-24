"""Relation attention and regulatory evidence encoding for MIL queries."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import cast, override

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from rico.domain.joint_response_graph import RELATIONS as GENE_RELATIONS
from rico.domain.joint_response_graph import RelationAttention, incoming_softmax
from rico.domain.mil.context import gene_context
from rico.domain.typed_regulatory_response_graph import (
    TypedRegulatoryLayer,
    TypedRegulatoryResponseCore,
    masked_softmax,
)

from .graph_neighborhoods import RegulatoryNeighborhoods
from .learned_identity import dynamic_seeds
from .tensors import GraphDescriptor, GraphPack, PackedEdges


def _active_weight(value: torch.Tensor, enabled: bool) -> torch.Tensor:
    """Leave gradients unset for absent relations so AdamW skips their weight decay."""
    return value if enabled else value.detach()


def apply_relation_attention(
    layer: TypedRegulatoryLayer,
    source: torch.Tensor,
    target: torch.Tensor,
    edge: PackedEdges,
    gates: torch.Tensor,
    eta: torch.Tensor,
    gene_target: torch.Tensor,
    active: list[bool] | None = None,
) -> torch.Tensor:
    """Batched projections and one segmented softmax over all 12 relations."""
    operators = [cast(RelationAttention, op) for op in layer.messages.values()]

    relation_count = len(operators)
    gene_count = len(GENE_RELATIONS)
    heads, head_width = operators[0].attention.shape
    width = heads * head_width

    kv_weight = torch.stack(
        [
            torch.cat(
                (
                    _active_weight(op.source.weight, edge["active"][r]),
                    _active_weight(op.value.weight, edge["active"][r]),
                )
            )
            for r, op in enumerate(operators)
        ]
    )
    q_weight = torch.stack(
        [
            _active_weight(op.target.weight, edge["active"][r])
            for r, op in enumerate(operators)
        ]
    )
    kv = torch.matmul(source[None], kv_weight.transpose(1, 2)).reshape(-1, 2 * width)
    q = torch.matmul(target[None], q_weight.transpose(1, 2)).reshape(-1, width)
    src = edge["relation"] * len(source) + edge["src"]
    dst = edge["relation"] * len(target) + edge["dst"]
    projected = kv.index_select(0, src).reshape(-1, 2, heads, head_width)
    k, v = projected[:, 0], projected[:, 1]
    attention_weights = torch.stack(
        [
            _active_weight(op.attention, edge["active"][r])
            for r, op in enumerate(operators)
        ]
    )
    attention = F.embedding(edge["relation"], attention_weights.flatten(1)).reshape(
        -1, heads, head_width
    )
    score = (
        F.leaky_relu(k + q.index_select(0, dst).reshape(-1, heads, head_width), 0.2)
        * attention
    ).sum(-1)
    score = score + edge["log_prior"][:, None]
    alpha = incoming_softmax(score, dst, relation_count * len(target))
    pair = torch.where(
        edge["relation"] >= gene_count, edge["pair"], torch.zeros_like(edge["pair"])
    )
    multiplier = torch.where(
        edge["relation"] >= gene_count,
        1 + eta * (gates.index_select(0, pair.clamp_min(0)) - 1),
        torch.ones_like(pair, dtype=source.dtype),
    )
    weighted = (alpha * multiplier[:, None])[..., None] * v
    message = source.new_zeros(
        (relation_count * len(target), heads, head_width)
    ).index_add(0, dst, weighted)
    message = message.reshape(relation_count, len(target), width).transpose(0, 1)
    present = edge["present"]
    if active is not None:
        present = present & torch.as_tensor(active, device=present.device)[None]
    logits = (target[:, None] * layer.gate[:, :width]).sum(-1) + (
        message * layer.gate[:, width:]
    ).sum(-1)
    established = masked_softmax(logits[:, :gene_count], present[:, :gene_count])
    regulatory = masked_softmax(logits[:, gene_count:], present[:, gene_count:])
    share = torch.where(
        present[:, :gene_count].any(1, keepdim=True),
        layer.regulatory_share_logit.sigmoid(),
        torch.ones_like(logits[:, :1]),
    )
    share = share * present[:, gene_count:].any(1, keepdim=True)
    weights = torch.cat((established * (1 - share), regulatory * share), 1)
    self_state = torch.where(
        gene_target[:, None],
        layer.self_projection(target),
        layer.region_self_projection(target),
    )
    blend = torch.where(
        gene_target[:, None],
        layer.mix_logit.sigmoid(),
        layer.region_mix_logit.sigmoid(),
    )
    blend = blend * present.any(1, keepdim=True)
    output = (1 - blend) * self_state + blend * (weights[..., None] * message).sum(1)
    return gene_context(
        layer, target, message, present, established, regulatory, output, gene_target
    )


class RegulatoryGraphEncoder(TypedRegulatoryResponseCore):
    _objective_evidence: tuple[torch.Tensor, torch.Tensor]

    """Same trainable model; evidence is encoded once per query call."""

    checkpoint_graph = False

    @contextmanager
    def reuse_evidence(self) -> Iterator[None]:
        """Share deterministic assay encodings within one objective only.

        Both masked queries and the complete FIT reconstruction use the same
        trainable evidence encoders. Never retain this autograd graph across
        optimizer updates or checkpoint recomputation.
        """
        if hasattr(self, "_objective_evidence"):
            raise RuntimeError("Evidence reuse contexts must not be nested")
        self._objective_evidence = self.all_evidence()
        try:
            yield
        finally:
            del self._objective_evidence

    def all_evidence(self) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "_objective_evidence"):
            return self._objective_evidence
        a = self.episode.regulatory
        context, element = a["profiles"], a["element_profiles"]
        binding = torch.cat(
            (a["occupancy_profiles"], a["context_occupancy_profiles"]), 1
        )
        if self.arm == "regulatory_flat":
            context, element, binding = (
                torch.zeros_like(context),
                torch.zeros_like(element),
                binding.clone(),
            )
            binding[:, :48] = 0
            binding[:, 51:] = 0
        encoded, _ = self.region_encoder(
            context, element, a["measured"], a["availability"]
        )
        region = self.occupancy_region_index
        atac = torch.cat((element[region, 0], context[region, 0]), 1)
        histone = torch.cat(
            (element[region, 1:11].flatten(1), context[region, 1:11].flatten(1)), 1
        )
        auxiliary = torch.cat(
            (
                a["measured"][region],
                a["region_log_length"][region, None],
                a["availability"][region, None].to(context.dtype),
            ),
            1,
        )
        occupancy = self.occupancy_encoder(binding, atac, histone, auxiliary)
        cis = (
            encoded.new_zeros(len(self.cis_region_index))
            if self.cis_gate == "unit"
            else self.cis_encoder(
                a["edge_features"], encoded.index_select(0, self.cis_region_index)
            )
        )
        return encoded, 2 * torch.cat((occupancy, cis)).sigmoid()

    def encode_neighborhood(
        self, pack: GraphPack, encoded: torch.Tensor, gates: torch.Tensor
    ) -> torch.Tensor:
        edges = pack.get("packed_edges")
        if edges is None:
            raise ValueError("MIL encoding requires packed relation edges")
        active = None if all(self.active) else self.active
        initial = pack["seed"] + self.text_projection(pack["text"])
        rp = pack["region_positions"]
        initial = initial.index_add(
            0, rp, encoded.index_select(0, pack["nodes"][rp] - self.episode.gene_count)
        )
        first = apply_relation_attention(
            cast(TypedRegulatoryLayer, self.layers[0]),
            initial,
            initial.index_select(0, pack["first"]),
            edges[0],
            gates,
            self.eta,
            pack["nodes"][pack["first"]] < self.episode.gene_count,
            active,
        )
        return apply_relation_attention(
            cast(TypedRegulatoryLayer, self.layers[1]),
            first,
            first.index_select(0, pack["root_first"]),
            edges[1],
            gates,
            self.eta,
            torch.ones(
                len(pack["root_first"]), dtype=torch.bool, device=initial.device
            ),
            active,
        )

    def preactivation(
        self, identity: torch.Tensor, graph: GraphDescriptor
    ) -> torch.Tensor:
        encoded, gates = self.all_evidence()
        fixed = (
            "packs" in graph
            and graph.get("hidden") is None
            and graph.get("values") is None
        )
        packs = graph.get("packs")
        chunk = graph.get("pack_chunk", self.chunk) if fixed else self.chunk
        episode = cast(RegulatoryNeighborhoods, self.episode)
        similarity = graph.get("similarity")
        hidden = graph.get("hidden")
        ranking = (
            None
            if similarity is None
            else (
                similarity
                if hidden is None
                else similarity.masked_fill(hidden[None], -torch.inf)
            ).topk(episode.proxy.candidates, dim=1)
        )
        prepare_pack = episode.prepare if ranking is None else episode.prepare_dynamic
        results = []
        for i, start in enumerate(range(0, len(identity), chunk)):
            pack = (
                packs[i]
                if fixed and packs is not None
                else prepare_pack(
                    graph["roots"][start : start + self.chunk],
                    graph.get("hidden"),
                    graph.get("values"),
                )
            )
            if ranking is not None:
                pack = dynamic_seeds(
                    episode,
                    pack,
                    graph["roots"][start : start + chunk],
                    hidden,
                    ranking,
                )
            capture = self.capture_remaining > 0
            if capture:
                self.capture_remaining -= 1
                # Sparse probes keep the reviewed attribution tensors/semantics.
                result = self.one(self.episode.reference_fields(pack), True)
            elif torch.is_grad_enabled() and self.checkpoint_graph:
                result = checkpoint(
                    self.encode_neighborhood,
                    pack,
                    encoded,
                    gates,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                result = self.encode_neighborhood(pack, encoded, gates)
            results.append(result)
        return self.student.body[0](identity) + self.graph_input(torch.cat(results))

    @override
    def forward(self, identity: torch.Tensor, graph: GraphDescriptor) -> torch.Tensor:
        hidden = self.preactivation(identity, graph)
        for layer in list(self.student.body)[1:]:
            hidden = layer(hidden)
        return self.student.project(hidden)
