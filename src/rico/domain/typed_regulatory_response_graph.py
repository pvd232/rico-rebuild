"""Typed gene-response / regulatory-evidence message passing, awaiting review.

Gene states and region states are both 64D but have different semantics. Each
cross-type relation therefore learns its own value/key/query translations.
Established gene relations retain their initialization. A learned group share
controls new relations inside each joint layer, not as a late graph residual.
"""
from __future__ import annotations

import math
import torch
from torch import nn

from rico.domain.joint_response_graph import JointLayer, RelationAttention, named_seed
from rico.domain.regulatory_response_graph import RELATIONS, RegulatoryResponseCore
from rico.domain.ag_context_route import apply_gene_route


def encoder(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, outputs), nn.SiLU(), nn.LayerNorm(outputs))


def masked_softmax(logits, present):
    masked = logits.masked_fill(~present, -torch.inf)
    masked = torch.where(present.any(1, keepdim=True), masked, torch.zeros_like(masked))
    return masked.softmax(1) * present


class ElementContextEncoder(nn.Module):
    """Encode element and centered context jointly, keeping modality blocks."""
    def __init__(self, seed, response_rms):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed, "typed_regulatory/region_encoder"))
            self.atac = encoder(32, 32)
            self.histone = encoder(320, 32)
            self.binding = encoder(9792, 32)
            self.measured = encoder(4, 32)
            self.fusion = encoder(129, 64)
            self.log_scale = nn.Parameter(torch.tensor(math.log(response_rms)))

    def forward(self, context, element, measured, available):
        mask = available[:, None].to(context.dtype)
        atac = self.atac(torch.cat((element[:, 0], context[:, 0]), 1)) * mask
        histone = self.histone(torch.cat((element[:, 1:11].flatten(1), context[:, 1:11].flatten(1)), 1)) * mask
        binding = self.binding(torch.cat((element[:, 11:].flatten(1), context[:, 11:].flatten(1)), 1)) * mask
        measured_embedding = self.measured(measured)
        evidence = self.fusion(torch.cat((atac, histone, binding, measured_embedding, mask), 1)) * self.log_scale.exp()
        return evidence, dict(AG_ATAC_embedding=atac, AG_histone_embedding=histone,
            AG_binding_embedding=binding, measured_embedding=measured_embedding, region_embedding=evidence)


class JointOccupancyGate(nn.Module):
    """Fuse regulator-specific binding with local chromatin evidence.

    Inputs: binding99, ATAC32, histone320, measured/length/availability6.
    The bounded output gate starts at one; no raw assay values are multiplied.
    """
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed, "typed_regulatory/occupancy_gate"))
            self.binding = encoder(99, 32)
            self.atac = encoder(32, 16)
            self.histone = encoder(320, 32)
            self.measured = encoder(6, 16)
            self.head = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, binding, atac, histone, measured):
        joint = torch.cat((self.binding(binding), self.atac(atac), self.histone(histone), self.measured(measured)), 1)
        return self.head(joint).squeeze(1)


class JointCisGate(nn.Module):
    """Combine published cis-link features with the multimodal region state."""
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed, "typed_regulatory/cis_gate"))
            self.link = encoder(6, 16)
            self.evidence = encoder(64, 32)
            self.head = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, link, evidence):
        return self.head(torch.cat((self.link(link), self.evidence(evidence)), 1)).squeeze(1)


class CrossTypeAttention(RelationAttention):
    """Independent learned coordinate translations for each traversal relation."""
    def __init__(self, seed, name):
        super().__init__(seed, name)
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed, name + "/typed_translations"))
            for projection in (self.value, self.source, self.target):
                nn.init.orthogonal_(projection.weight)

    def forward(self, source, target, edge, support, eta):
        # The existing operator uses 1 + eta * support. Here eta is fixed at 1
        # and support is gate-1, retaining bounded gates on singleton edges.
        return super().forward(source, target, edge, support - 1, eta)


class TypedRegulatoryLayer(JointLayer):
    def __init__(self, seed, layer, initial_regulatory_share):
        super().__init__(seed, layer)
        for relation in RELATIONS[8:]:
            self.messages[relation] = CrossTypeAttention(seed, f"layer{layer}/{relation}")
        inherited_gate = self.gate.detach().clone()
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed, f"layer{layer}/typed_combination"))
            extra = torch.randn(4, 128) * (.001 / math.sqrt(128))
            self.gate = nn.Parameter(torch.cat((inherited_gate, extra), 0))
            self.region_self_projection = nn.Linear(64, 64, bias=False)
            nn.init.eye_(self.region_self_projection.weight)
            self.region_mix_logit = nn.Parameter(torch.tensor(math.log(.38 / .62)))
            self.regulatory_share_logit = nn.Parameter(torch.tensor(math.log(initial_regulatory_share / (1 - initial_regulatory_share))))

    def forward(self, source, target, edges, active, support, eta, gene_target, capture=False):
        messages, presence, attention = [], [], {}
        for index, relation in enumerate(RELATIONS):
            if active[index]:
                message, present, details = self.messages[relation](
                    source, target, edges[index], support if index >= 8 else None, eta)
            else:
                message, present, details = torch.zeros_like(target), torch.zeros(len(target), dtype=torch.bool, device=target.device), None
            messages.append(message)
            presence.append(present)
            if capture and details is not None:
                attention[relation] = details

        message = torch.stack(messages, 1)
        present = torch.stack(presence, 1)
        logits = (target[:, None, :] * self.gate[:, :64]).sum(-1) + (message * self.gate[:, 64:]).sum(-1)
        established = masked_softmax(logits[:, :8], present[:, :8])
        regulatory = masked_softmax(logits[:, 8:], present[:, 8:])
        has_established = present[:, :8].any(1, keepdim=True)
        has_regulatory = present[:, 8:].any(1, keepdim=True)
        share = torch.where(has_established, self.regulatory_share_logit.sigmoid(), torch.ones_like(logits[:, :1]))
        share = share * has_regulatory
        weights = torch.cat((established * (1 - share), regulatory * share), 1)
        contributions = weights[:, :, None] * message
        self_state = torch.where(gene_target[:, None], self.self_projection(target), self.region_self_projection(target))
        blend = torch.where(gene_target[:, None], self.mix_logit.sigmoid(), self.region_mix_logit.sigmoid())
        blend = blend * present.any(1, keepdim=True)
        output = (1 - blend) * self_state + blend * contributions.sum(1)
        output = apply_gene_route(self,target,message,present,established,regulatory,share,output,gene_target)
        return output, dict(message=message, relation_weight=weights, contribution=contributions,
            relation_logits=logits, present=present, regulatory_share=share, output=output, attention=attention)


class TypedRegulatoryResponseCore(RegulatoryResponseCore):
    def __init__(self, base, episode, seed, arm, chunk, initial_regulatory_share=.05, cis_gate='learned'):
        if not 0 < initial_regulatory_share < 1:
            raise ValueError("Initial regulatory share must be strictly between zero and one")
        if cis_gate not in ('learned', 'unit'):
            raise ValueError('cis_gate must be learned or unit')
        super().__init__(base, episode, seed, arm, chunk)
        device = base.graph_input.weight.device
        self.layers = nn.ModuleList([TypedRegulatoryLayer(seed, layer, initial_regulatory_share) for layer in range(2)]).to(device)
        response_rms = float(episode.values.square().mean().sqrt())
        self.region_encoder = ElementContextEncoder(seed, response_rms).to(device)
        self.occupancy_encoder = JointOccupancyGate(seed).to(device)
        self.cis_encoder = JointCisGate(seed).to(device)
        self.cis_gate = cis_gate
        if cis_gate == 'unit':
            self.cis_encoder.requires_grad_(False)
        self.register_buffer("occupancy_region_index", torch.as_tensor(episode.regulatory["occupancy_region"], device=device), persistent=False)
        self.register_buffer("cis_region_index", torch.as_tensor(episode.regulatory["edge_regions"], device=device), persistent=False)

    def evidence_gates(self, pack, indices, context, element, measured, encoded, capture):
        assets = self.episode.regulatory
        pairs = torch.unique(torch.cat([edge[3] for layer in pack["edges"] for edge in layer[8:]]))
        offset = len(self.occupancy_region_index)
        occupancy_ids = pairs[pairs < offset]
        cis_ids = pairs[pairs >= offset] - offset
        local = indices.new_full((self.episode.region_count,), -1)
        local[indices] = torch.arange(len(indices), device=indices.device)
        occupancy_regions = local[self.occupancy_region_index[occupancy_ids]]
        cis_regions = local[self.cis_region_index[cis_ids]]
        if (occupancy_regions < 0).any() or (cis_regions < 0).any():
            raise ValueError("Edge refers to a region outside the compiled query graph")

        binding = torch.cat((assets["occupancy_profiles"][occupancy_ids], assets["context_occupancy_profiles"][occupancy_ids]), 1)
        if self.arm == "regulatory_flat":
            binding = binding.clone()
            binding[:, :48] = 0
            binding[:, 51:] = 0
        if capture:
            binding = binding.detach().requires_grad_(True)
        atac = torch.cat((element[occupancy_regions, 0], context[occupancy_regions, 0]), 1)
        histone = torch.cat((element[occupancy_regions, 1:11].flatten(1), context[occupancy_regions, 1:11].flatten(1)), 1)
        auxiliary = torch.cat((measured[occupancy_regions],
            assets["region_log_length"][indices[occupancy_regions], None],
            assets["availability"][indices[occupancy_regions], None].to(context.dtype)), 1)
        occupancy_logits = self.occupancy_encoder(binding, atac, histone, auxiliary)
        cis_logits = (encoded.new_zeros(len(cis_ids)) if self.cis_gate == 'unit' else
                      self.cis_encoder(assets["edge_features"][cis_ids], encoded[cis_regions]))
        selected_gates = 2 * torch.cat((occupancy_logits, cis_logits)).sigmoid()
        gates = context.new_ones(offset + len(self.cis_region_index)).index_copy(0, pairs, selected_gates)
        return gates, dict(AG_occupancy_binding=binding, AG_occupancy_ATAC=atac,
            AG_occupancy_histone=histone, occupancy_auxiliary=auxiliary,
            occupancy_gate_logits=occupancy_logits, cis_gate_logits=cis_logits,
            regulatory_edge_gate=selected_gates)

    def one(self, pack, capture=False):
        assets = self.episode.regulatory
        indices = pack["unique_regions"]
        context, element, measured = assets["profiles"][indices], assets["element_profiles"][indices], assets["measured"][indices]
        if self.arm == "regulatory_flat":
            context, element = torch.zeros_like(context), torch.zeros_like(element)
        if capture:
            context = context.detach().requires_grad_(True)
            element = element.detach().requires_grad_(True)
            measured = measured.detach().requires_grad_(True)
        encoded, fields = self.region_encoder(context, element, measured, assets["availability"][indices])
        gates, gate_fields = self.evidence_gates(pack, indices, context, element, measured, encoded, capture)
        text = self.text_projection(pack["text"])
        initial = (pack["seed"] + text).index_add(0, pack["region_positions"], encoded[pack["inverse_regions"]])
        first, first_details = self.layers[0](initial, initial[pack["first"]], pack["edges"][0], self.active, gates, self.eta,
            pack["nodes"][pack["first"]] < self.episode.gene_count, capture)
        graph, second_details = self.layers[1](first, first[pack["root_first"]], pack["edges"][1], self.active, gates, self.eta,
            torch.ones(len(pack["root_first"]), dtype=torch.bool, device=initial.device), capture)
        if capture:
            fields.update(gate_fields)
            fields.update(AG_profiles=context, AG_element_profiles=element, measured_input=measured,
                GenePT_addition=text, initial=initial, graph=graph)
            for layer, details in enumerate((first_details, second_details)):
                for name in ("message", "contribution", "relation_logits", "present"):
                    fields[f"layer{layer}_{name}"] = details[name]
                fields[f"layer{layer}_weights"] = details["relation_weight"]
                fields[f"regulatory_share_layer{layer}"] = details["regulatory_share"]
            attention = (first_details["attention"], second_details["attention"])
            for value in fields.values():
                if value.requires_grad:
                    value.retain_grad()
            for layer in attention:
                for details in layer.values():
                    for value in details.values():
                        if value.requires_grad:
                            value.retain_grad()
            self.records.append(dict(fields=fields, attention=attention,
                region_ids=indices.detach(), gene_target=(pack["nodes"][pack["first"]] < self.episode.gene_count)))
        return graph
