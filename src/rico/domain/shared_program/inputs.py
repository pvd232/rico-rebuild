"""Validated tensor-only boundary for prepared response/program inputs."""
from __future__ import annotations
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from rico.domain.resident_regulatory_graph import ResidentRegulatoryEpisodes
from .serialization import file_sha256, tensor_sha256
from .proxies import proxy_pack

EPISODE_FIELDS = ('n', 'row', 'values', 'similarity', 'roots', 'text', 'regulatory',
                  'gene_count', 'region_count', 'node_table', 'first_table', 'root_table',
                  'edge_tables', 'active_relations')

@torch.no_grad()
def proxy_geometry(ep, split_rows, state):
    """Fit proxy normalization on FIT genes and retain its input identity."""
    proxy_family=state.get('proxy_family',state['family'])
    if proxy_family.shape!=state['family'].shape or not torch.isfinite(proxy_family).all():
        raise ValueError('Invalid proxy descriptor axis or values')
    family = proxy_family.new_zeros(ep.gene_count,64)
    for split in split_rows:
        family[ep.roots[split]] = proxy_family[split_rows[split]]
    support = family[ep.roots['fit']]
    normalized = F.normalize((family-support.mean(0))/support.std(0,unbiased=False).clamp_min(1e-6),dim=1)
    similarity = normalized @ normalized[ep.roots['fit']].T
    return dict(similarity=similarity, family_sha256=tensor_sha256(proxy_family),
                graph_values_sha256=tensor_sha256(state['graph_values']))

class PreparedRegulatoryEpisodes(ResidentRegulatoryEpisodes):
    """Resident execution from a declared tensor schema, without historical objects."""
    def __init__(self, tensors):
        if set(tensors) != set(EPISODE_FIELDS):
            raise ValueError('Prepared episode schema differs')
        for name in EPISODE_FIELDS:
            setattr(self, name, tensors[name])
        if self.row.ndim != 1 or self.gene_count != len(self.row):
            raise ValueError('Invalid prepared gene axis')
        if self.n != len(self.roots['fit']) or self.values.shape != (self.n, 64):
            raise ValueError('Invalid FIT response observations')
        self.ordinary_top = self.similarity.topk(17, dim=-1)
        self.cache = {}
        self.fixed_descriptors = {}

    def prepare(self, roots, hidden=None, values=None):
        pack = super().prepare(roots,hidden,values)
        if getattr(self,'biological_active',False):
            if values is not None:raise ValueError('Biological proxies use declared graph observations')
            pack=proxy_pack(self,pack,roots,hidden)
        return pack

    def hide(self, idx, generator):
        hidden = torch.zeros(self.n, dtype=torch.bool, device=idx.device)
        hidden[idx] = True
        count = max(len(idx), math.ceil(.2 * self.n))
        pool = torch.where(~hidden)[0]
        order = torch.randperm(len(pool), generator=generator, device=idx.device)
        hidden[pool[order[:count-len(idx)]]] = True
        return hidden

@dataclass
class ResponseEnvironment:
    context: dict
    fit: dict
    episodes: PreparedRegulatoryEpisodes
    keys: torch.Tensor
    shifts: dict
    targets: dict
    offsets: dict
    mechanism_graph: dict

@dataclass
class PreparedResponseData:
    response_deltas: torch.Tensor
    fit_truth: torch.Tensor
    fit_loss_targets: torch.Tensor
    identity: torch.Tensor
    split_rows: dict
    perturbations: dict
    gene_ids: list
    episodes: PreparedRegulatoryEpisodes
    templates: dict
    mechanism_graph: dict
    normalized_responses: torch.Tensor
    gene_mse_scale: torch.Tensor
    interaction_scalar: float
    offsets: dict
    tune_truth: torch.Tensor | None = None

    @classmethod
    def from_payload(cls, payload):
        if payload.get('schema_version') != 2:
            raise ValueError('Expected tensor-only prepared input schema 2')
        args = dict(payload['data'])
        args['episodes'] = PreparedRegulatoryEpisodes(args['episodes'])
        args['mechanism_graph'] = {
            k: v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
            for k, v in args['mechanism_graph'].items()}
        data = cls(**args)
        if data.response_deltas.shape != data.fit_truth.shape or data.fit_loss_targets.shape != data.fit_truth.shape:
            raise ValueError('FIT response and truth axes differ')
        if data.response_deltas.shape[1] != len(data.gene_ids):
            raise ValueError('Output gene axis differs')
        return data

    def fit_view(self, state):
        device = self.response_deltas.device
        rows = self.split_rows['fit'].to(device)
        family = (self.identity.new_zeros(len(rows),64) if 'biological_inputs' in state else state['family'][rows])
        identity = torch.cat((family, self.identity[rows, 64:], state['control']['fit']), 1)
        return dict(memory=state['memory'], decoder=state['basis'], matched=self.response_deltas,
                    mean=state['memory_mean'], std=state['memory_std'], shift=state['shift']['fit'],
                    reliability=state['reliability'], reliability_raw=state['reliability_raw'],
                    global_truth=self.fit_loss_targets, identity=identity)

    @torch.no_grad()
    def install_graph(self, state):
        ep = self.episodes
        geometry = getattr(self, 'prepared_proxy_geometry', None)
        if geometry is None:
            geometry = proxy_geometry(ep, self.split_rows, state)
        if geometry['family_sha256'] != tensor_sha256(state.get('proxy_family',state['family'])):
            raise ValueError('Compiled graph proxy identity differs')
        if geometry['graph_values_sha256'] != tensor_sha256(state['graph_values']):
            raise ValueError('Compiled graph response observations differ')
        ep.similarity = geometry['similarity']
        ep.ordinary_top = ep.similarity.topk(17, dim=-1)
        ep.values = state['graph_values']
        ep.cache.clear()
        descriptors = {}
        for split, template in self.templates.items():
            packs = []
            for block, old in enumerate(template['packs']):
                roots = template['roots'][block*template['pack_chunk']:(block+1)*template['pack_chunk']]
                pack = dict(old)
                nodes = pack['nodes']; gp = torch.nonzero(nodes < ep.gene_count).flatten(); gn = nodes[gp]
                qr = ep.row[roots][pack['owner'][gp]]; top = ep.ordinary_top
                candidates, scores = top.indices[gn], top.values[gn]
                valid = (candidates != qr[:, None]) | (qr[:, None] < 0)
                position = torch.arange(17,device=nodes.device).expand_as(candidates)
                select = position.masked_fill(~valid,18).topk(16,largest=False,sorted=True).indices
                donors, logits = candidates.gather(1,select), scores.gather(1,select)
                if bool(((donors == qr[:,None]) & (qr[:,None] >= 0)).any()):
                    raise ValueError('Query response entered graph observations')
                proxy = ((logits/.18).softmax(-1)[...,None] * ep.values[donors]).sum(1)
                row = ep.row[gn]; observed = (row >= 0) & (row != qr)
                seed = ep.values.new_zeros(len(nodes),64)
                seed[gp] = torch.where(observed[:,None],ep.values[row.clamp_min(0)],proxy)
                pack['seed'] = seed; pack['text'] = torch.zeros_like(seed)
                pack['text'][gp] = ep.text[gn] * (~observed)[:,None]
                packs.append(pack)
            descriptors[split] = dict(template, packs=packs)
        ep.fixed_descriptors = descriptors
        return descriptors

    def environment(self, state):
        if 'unified_inputs' in state:
            inputs=state['unified_inputs'];ep=self.episodes
            if list(inputs['gene_hgnc_ids'])!=list(ep.regulatory['hgnc_ids']):raise ValueError('Unified gene axis mismatch')
            ep.similarity=inputs['proxy_similarity'];ep.ordinary_top=ep.similarity.topk(17,dim=-1)
            ep.values=state['graph_values'];ep.cache.clear()
            features={s:self.identity.new_zeros(len(rows),176) for s,rows in self.split_rows.items()}
            context=dict(memory=state['memory'],decoder=state['basis'],student_features=features,
                graph=self.templates,perts=self.perturbations,unified_inputs=inputs,
                interaction_features={s:self.identity[rows,64:].detach().clone() for s,rows in self.split_rows.items()})
            targets={'fit':self.fit_truth}
            if self.tune_truth is not None:targets['tune']=self.tune_truth
            return ResponseEnvironment(context,self.fit_view(state),ep,state['keys'],state['shift'],targets,self.offsets,self.mechanism_graph)
        biological = state.get('biological_inputs')
        family = (self.identity.new_zeros(len(self.identity),64) if biological is not None
                  else state.get('student_family', state['family']))
        features = {s: torch.cat((family[self.split_rows[s]],
                                  self.identity[self.split_rows[s],64:]),1) for s in self.perturbations}
        if biological is None:
            graph=self.install_graph(state)
        else:
            # Only graph topology and independent GenePT text remain prepared.
            # Numerical seeds are reconstructed from live membership encodings.
            ep=self.episodes;ep.values=state['graph_values']
            ep.similarity=ep.values.new_zeros(ep.gene_count,ep.n)
            ep.ordinary_top=ep.similarity.topk(17,dim=-1);ep.cache.clear()
            graph={s:dict(t,packs=[{k:v for k,v in p.items() if k not in ('seed','text')}
                                  for p in t['packs']]) for s,t in self.templates.items()}
        context = dict(memory=state['memory'], decoder=state['basis'], student_features=features,
                       graph=graph, perts=self.perturbations)
        if 'graph_annotation_inputs' in state:
            context['graph_annotation_inputs'] = state['graph_annotation_inputs']
        if 'student_family' in state:
            if biological is not None or family.shape != state['family'].shape or not torch.isfinite(family).all():
                raise ValueError('Invalid isolated student Family64 intervention')
            # Preserve the original noise distribution when ablating an input.
            context['student_family_noise_std'] = state['family'][self.split_rows['fit']].std(0, unbiased=False)
        if biological is not None:context['biological_inputs']=biological
        targets = {'fit': self.fit_truth}
        if self.tune_truth is not None:
            targets['tune'] = self.tune_truth
        return ResponseEnvironment(context,self.fit_view(state),self.episodes,state['keys'],
                                   state['shift'],targets,self.offsets,self.mechanism_graph)


def read_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get('schema_version') != 2:
        raise ValueError('Migrate the prepared inputs to schema 2 first')
    return manifest


def load_tensor_input(name, path, manifest, *, device='cuda'):
    if file_sha256(path) != manifest['files'][name]['sha256']:
        raise ValueError(f'Prepared input hash mismatch: {name}')
    return torch.load(path, map_location=device, weights_only=True)


def load_response_data(path, manifest, *, device='cuda'):
    return PreparedResponseData.from_payload(load_tensor_input('response_data',path,manifest,device=device))
