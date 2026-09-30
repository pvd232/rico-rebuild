"""GPU-resident execution of the reviewed typed regulatory graph.

Topology compilation is a one-time CPU operation. Ragged minibatches are
assembled by tensor gathers; fixed full-split packs are retained on device.
Only execution changes: parameters, edge order, donor masks and loss stay fixed.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from rico.domain.joint_response_graph import incoming_softmax
from rico.domain.regulatory_response_graph import RegulatoryEpisodes, RELATIONS
from rico.domain.typed_regulatory_response_graph import TypedRegulatoryResponseCore, masked_softmax
from rico.domain.ag_context_route import apply_gene_route


def packed_edges(edges, source_count, target_count):
    """Relation-major edge order preserves every original segmented sum."""
    device = edges[0][0].device
    relation = torch.cat([torch.full_like(e[0], r) for r, e in enumerate(edges)])
    src, dst, prior, pair = (torch.cat([e[k] for e in edges]) for k in range(4))
    present = torch.zeros((len(RELATIONS) * target_count,), dtype=torch.bool, device=device)
    present[relation * target_count + dst] = True
    return dict(src=src, dst=dst, relation=relation, prior=prior, log_prior=prior.log(), pair=pair,
                present=present.reshape(len(RELATIONS), target_count).T,
                source_count=source_count, target_count=target_count,
                active=tuple(bool(len(e[0])) for e in edges))


@torch.no_grad()
def coalesce_fixed_descriptor(graph, packs_per_group=8):
    """Combine independent fixed episodes without rebuilding or changing edges.

    All offsets/layouts are compiled once on CUDA. Query identities and student
    MLP batches are unchanged; only independent graph chunks are coalesced.
    """
    if graph.get('hidden') is not None or graph.get('values') is not None:
        raise ValueError('Only fixed unmasked descriptors may be coalesced')
    if packs_per_group<1:raise ValueError('packs_per_group must be positive')
    merged=[]
    for start in range(0,len(graph['packs']),packs_per_group):
        group=graph['packs'][start:start+packs_per_group]
        node_offsets=[];first_offsets=[];query_offsets=[];ns=fs=qs=0
        for pack in group:
            node_offsets.append(ns);first_offsets.append(fs);query_offsets.append(qs)
            ns+=len(pack['nodes']);fs+=len(pack['first']);qs+=len(pack['root_first'])
        cat=lambda key:torch.cat([pack[key] for pack in group])
        result={k:cat(k) for k in ('seed','text','nodes')}
        for key,offsets in [('owner',query_offsets),('first',node_offsets),
                            ('root_first',first_offsets),('region_positions',node_offsets)]:
            result[key]=torch.cat([pack[key]+offset for pack,offset in zip(group,offsets)])
        layers=[]
        for layer in range(2):
            es=[pack['packed_edges'][layer] for pack in group]
            so=node_offsets if layer==0 else first_offsets
            to=first_offsets if layer==0 else query_offsets
            e={k:torch.cat([x[k] for x in es]) for k in ('pair','relation','prior','log_prior','present')}
            e.update(src=torch.cat([x['src']+o for x,o in zip(es,so)]),
                     dst=torch.cat([x['dst']+o for x,o in zip(es,to)]),
                     source_count=ns if layer==0 else fs,target_count=fs if layer==0 else qs,
                     active=tuple(any(x['active'][r] for x in es) for r in range(12)))
            layers.append(e)
        result['packed_edges']=layers;merged.append(result)
    return dict(graph,packs=merged,pack_chunk=graph['pack_chunk']*packs_per_group)


class ResidentRegulatoryEpisodes(RegulatoryEpisodes):
    """CSR tables for arbitrary root batches and reusable full-split packs."""

    @classmethod
    def from_episode(cls, episode, chunk):
        self = cls.__new__(cls)
        self.__dict__.update(episode.__dict__)
        self.cache = {}
        device = self.values.device

        def upload(parts):
            lengths = np.asarray([len(x) for x in parts], np.int64)
            offsets = np.r_[0, lengths.cumsum()]
            return (torch.as_tensor(np.concatenate(parts), device=device),
                    torch.as_tensor(offsets, device=device))

        self.node_table = upload([p['nodes'] for p in self.plans])
        self.first_table = upload([p['first'] for p in self.plans])
        self.root_table = torch.tensor([p['root'] for p in self.plans], device=device)
        self.edge_tables = []
        self.active_relations = []
        for layer in range(2):
            parts = [[np.concatenate([p['edges'][layer][r][k] for r in range(12)])
                      for p in self.plans] for k in range(4)]
            relations = [np.concatenate([np.full(len(p['edges'][layer][r][0]), r, np.int64)
                                        for r in range(12)]) for p in self.plans]
            arrays = [upload(p) for p in parts + [relations]]
            self.edge_tables.append((tuple(x[0] for x in arrays), arrays[0][1]))
            self.active_relations.append(tuple(any(len(p['edges'][layer][r][0]) for p in self.plans) for r in range(12)))
        self.fixed_descriptors = {}
        # Build with the independent reference compiler once, before training.
        for split, roots in self.roots.items():
            packs = []
            for start in range(0, len(roots), chunk):
                pack = RegulatoryEpisodes.prepare(self, roots[start:start + chunk])
                pack['packed_edges'] = [packed_edges(es, len(pack['nodes']) if k == 0 else len(pack['first']),
                                                     len(pack['first']) if k == 0 else len(pack['root_first']))
                                        for k, es in enumerate(pack['edges'])]
                packs.append(pack)
            self.fixed_descriptors[split] = dict(roots=roots, hidden=None, values=None, packs=packs, pack_chunk=chunk)
        self.cache.clear()  # packs are owned by descriptors; no CPU tuple lookups in forward
        return self

    @staticmethod
    def gather_rows(table, roots):
        """Ragged CUDA gather. Shape discovery may sync; values never leave CUDA."""
        _, pointer = table
        length = pointer[roots + 1] - pointer[roots]
        starts = length.cumsum(0) - length
        owner = torch.repeat_interleave(torch.arange(len(roots), device=roots.device), length)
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
            layers.append(dict(src=src, dst=dst, pair=pair, relation=relation, prior=prior, log_prior=prior.log(),
                               present=present.reshape(12, count).T,
                               source_count=len(nodes) if layer == 0 else len(first), target_count=count,
                               active=self.active_relations[layer]))

        gp = torch.nonzero(nodes < self.gene_count).flatten()
        gn = nodes[gp]
        qr = self.row[roots][owner[gp]]
        top = self.ordinary_top if hidden is None else self.similarity.masked_fill(hidden[None], -torch.inf).topk(17, dim=-1)
        candidates, scores = top.indices[gn], top.values[gn]
        valid = (candidates != qr[:, None]) | (qr[:, None] < 0)
        position = torch.arange(17, device=roots.device).expand_as(candidates)
        select = position.masked_fill(~valid, 18).topk(16, largest=False, sorted=True).indices
        donors, logits = candidates.gather(1, select), scores.gather(1, select)
        torch._assert_async(torch.isfinite(logits).all(), 'Insufficient eligible donors')
        proxy = ((logits / .18).softmax(-1)[..., None] * values[donors]).sum(1)
        row = self.row[gn]
        observed = (row >= 0) & (row != qr)
        if hidden is not None:
            observed &= ~hidden[row.clamp_min(0)]
        seed = values.new_zeros((len(nodes), 64))
        text = torch.zeros_like(seed)
        seed[gp] = torch.where(observed[:, None], values[row.clamp_min(0)], proxy)
        text[gp] = self.text[gn] * (~observed)[:, None]
        rp = torch.nonzero(nodes >= self.gene_count).flatten()
        return dict(seed=seed, text=text, nodes=nodes, owner=owner, first=first, root_first=root_first,
                    packed_edges=layers, region_positions=rp)

    def reference_fields(self, pack):
        """Materialize reference-only views for the sparse attribution probes."""
        if 'edges' not in pack:
            pack['edges'] = [[tuple(e[k][e['relation'] == r] for k in ('src', 'dst', 'prior', 'pair'))
                              for r in range(12)] for e in pack['packed_edges']]
        if 'unique_regions' not in pack:
            pack['unique_regions'], pack['inverse_regions'] = torch.unique(
                pack['nodes'][pack['region_positions']] - self.gene_count, return_inverse=True)
        return pack


def vectorized_layer(layer, source, target, edge, gates, eta, gene_target, active=None):
    """Batched projections and one segmented softmax over all 12 relations."""
    operators = list(layer.messages.values())
    # Keeping the registered parameters preserves optimizer/state-dict identity.
    # A permanently absent relation must retain grad=None, so AdamW does not
    # apply decay to a parameter the reference execution never touches.
    def weight(value, r):
        return value if edge['active'][r] else value.detach()
    kv_weight = torch.stack([torch.cat((weight(op.source.weight, r), weight(op.value.weight, r))) for r, op in enumerate(operators)])
    q_weight = torch.stack([weight(op.target.weight, r) for r, op in enumerate(operators)])
    kv = torch.matmul(source[None], kv_weight.transpose(1, 2)).reshape(-1, 128)
    q = torch.matmul(target[None], q_weight.transpose(1, 2)).reshape(-1, 64)
    src = edge['relation'] * len(source) + edge['src']
    dst = edge['relation'] * len(target) + edge['dst']
    projected = kv.index_select(0, src).reshape(-1, 2, 2, 32)
    k, v = projected[:, 0], projected[:, 1]
    attention = torch.stack([weight(op.attention, r) for r, op in enumerate(operators)]).index_select(0,edge['relation'])
    score = (F.leaky_relu(k + q.index_select(0, dst).reshape(-1, 2, 32), .2) * attention).sum(-1)
    score = score + edge['log_prior'][:, None]
    alpha = incoming_softmax(score, dst, 12 * len(target))
    pair = torch.where(edge['relation'] >= 8, edge['pair'], torch.zeros_like(edge['pair']))
    multiplier = torch.where(edge['relation'] >= 8, 1 + eta * (gates.index_select(0,pair.clamp_min(0)) - 1), torch.ones_like(pair, dtype=source.dtype))
    weighted = (alpha * multiplier[:, None])[..., None] * v
    message = source.new_zeros((12 * len(target), 2, 32)).index_add(0, dst, weighted)
    message = message.reshape(12, len(target), 64).transpose(0, 1)
    present = edge['present']
    if active is not None:
        present = present & torch.as_tensor(active, device=present.device)[None]
    logits = (target[:, None] * layer.gate[:, :64]).sum(-1) + (message * layer.gate[:, 64:]).sum(-1)
    established = masked_softmax(logits[:, :8], present[:, :8])
    regulatory = masked_softmax(logits[:, 8:], present[:, 8:])
    share = torch.where(present[:, :8].any(1, keepdim=True), layer.regulatory_share_logit.sigmoid(), torch.ones_like(logits[:, :1]))
    share = share * present[:, 8:].any(1, keepdim=True)
    weights = torch.cat((established * (1 - share), regulatory * share), 1)
    self_state = torch.where(gene_target[:, None], layer.self_projection(target), layer.region_self_projection(target))
    blend = torch.where(gene_target[:, None], layer.mix_logit.sigmoid(), layer.region_mix_logit.sigmoid())
    blend = blend * present.any(1, keepdim=True)
    output=(1 - blend) * self_state + blend * (weights[..., None] * message).sum(1)
    return apply_gene_route(layer,target,message,present,established,regulatory,share,output,gene_target)


class ResidentTypedRegulatoryCore(TypedRegulatoryResponseCore):
    """Same trainable model; evidence is encoded once per query call."""

    checkpoint_graph = False

    @contextmanager
    def reuse_evidence(self):
        """Share deterministic assay encodings within one objective only.

        Both masked queries and the complete FIT reconstruction use the same
        trainable evidence encoders. Never retain this autograd graph across
        optimizer updates or checkpoint recomputation.
        """
        if hasattr(self, '_objective_evidence'):
            raise RuntimeError('Evidence reuse contexts must not be nested')
        self._objective_evidence = self.all_evidence()
        try:
            yield
        finally:
            del self._objective_evidence

    def all_evidence(self):
        if hasattr(self, '_objective_evidence'):
            return self._objective_evidence
        a = self.episode.regulatory
        context, element = a['profiles'], a['element_profiles']
        binding = torch.cat((a['occupancy_profiles'], a['context_occupancy_profiles']), 1)
        if self.arm == 'regulatory_flat':
            context, element, binding = torch.zeros_like(context), torch.zeros_like(element), binding.clone()
            binding[:, :48] = 0
            binding[:, 51:] = 0
        encoded, _ = self.region_encoder(context, element, a['measured'], a['availability'])
        region = self.occupancy_region_index
        atac = torch.cat((element[region, 0], context[region, 0]), 1)
        histone = torch.cat((element[region, 1:11].flatten(1), context[region, 1:11].flatten(1)), 1)
        auxiliary = torch.cat((a['measured'][region], a['region_log_length'][region, None],
                               a['availability'][region, None].to(context.dtype)), 1)
        occupancy = self.occupancy_encoder(binding, atac, histone, auxiliary)
        cis = (encoded.new_zeros(len(self.cis_region_index)) if self.cis_gate == 'unit' else
               self.cis_encoder(a['edge_features'], encoded.index_select(0,self.cis_region_index)))
        return encoded, 2 * torch.cat((occupancy, cis)).sigmoid()

    def one_resident(self, pack, encoded, gates):
        active = None if all(self.active) else self.active
        initial = pack['seed'] + self.text_projection(pack['text'])
        rp = pack['region_positions']
        initial = initial.index_add(0, rp, encoded.index_select(0,pack['nodes'][rp] - self.episode.gene_count))
        first = vectorized_layer(self.layers[0], initial, initial.index_select(0,pack['first']), pack['packed_edges'][0],
                                 gates, self.eta, pack['nodes'][pack['first']] < self.episode.gene_count, active)
        return vectorized_layer(self.layers[1], first, first.index_select(0,pack['root_first']), pack['packed_edges'][1],
                                gates, self.eta, torch.ones(len(pack['root_first']), dtype=torch.bool, device=initial.device), active)

    def preactivation(self, identity, graph):
        encoded, gates = self.all_evidence()
        fixed = 'packs' in graph and graph.get('hidden') is None and graph.get('values') is None
        chunk = graph['pack_chunk'] if fixed else self.chunk
        results = []
        for i, start in enumerate(range(0, len(identity), chunk)):
            pack = (graph['packs'][i] if fixed else
                    self.episode.prepare(graph['roots'][start:start + self.chunk], graph.get('hidden'), graph.get('values')))
            capture = self.capture_remaining > 0
            if capture:
                self.capture_remaining -= 1
                # Sparse probes keep the reviewed attribution tensors/semantics.
                result = self.one(self.episode.reference_fields(pack), True)
            elif torch.is_grad_enabled() and self.checkpoint_graph:
                result = checkpoint(self.one_resident, pack, encoded, gates, use_reentrant=False, preserve_rng_state=False)
            else:
                result = self.one_resident(pack, encoded, gates)
            results.append(result)
        return self.student.body[0](identity) + self.graph_input(torch.cat(results))

    def forward(self, identity, graph):
        hidden = self.preactivation(identity, graph)
        for layer in list(self.student.body)[1:]:
            hidden = layer(hidden)
        prototype = F.normalize(self.student.proto(hidden), dim=1)
        return F.normalize(self.student.weight(hidden).softmax(1) * prototype, dim=1)

