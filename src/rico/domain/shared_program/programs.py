"""Typed process seeding, pooling and learned composition in fixed response space."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def spectral(w):
    return torch.linalg.eigvalsh(w.T@w)[-1].clamp_min(0).sqrt()


class DirectActivities(nn.Module):
    def __init__(self, graph, device):
        super().__init__()
        self.n_states = len(graph['state_ids'])
        counts = np.bincount(graph['seed_query'], minlength=len(graph['hgnc_ids']))
        shape = (len(counts), max(1, int(counts.max())))
        nodes, roles = np.zeros(shape, np.int64), np.zeros(shape, np.int64)
        values, cursor = np.zeros(shape, np.float32), np.zeros(len(counts), np.int64)
        for q, n, r, v in zip(graph['seed_query'], graph['seed_node'], graph['seed_role'], graph['seed_value']):
            k = cursor[q]; nodes[q,k] = n; roles[q,k] = r; values[q,k] = v; cursor[q] += 1
        for name, value in (('nodes',nodes), ('roles',roles), ('values',values)):
            self.register_buffer(name, torch.as_tensor(value, device=device), persistent=False)
        self.seed_logits = nn.Parameter(torch.zeros(7, device=device))
        self.seed_logits.data[3:] = math.atanh(-.1)

    def forward(self, queries):
        effects = torch.cat((-self.seed_logits[:2].sigmoid(), self.seed_logits[2:3].sigmoid(), self.seed_logits[3:].tanh()))
        value = self.values[queries]*effects[self.roles[queries]]
        seed = value.new_zeros(len(queries), self.n_states).scatter_add(1, self.nodes[queries], value)
        return seed.tanh()


class ProcessProgramEncoder(nn.Module):
    def __init__(self, graph, basis, rank=32, *, depth=0, fields=1, fallback='pooled'):
        super().__init__()
        if depth not in (0,12) or fields not in (1,8,rank+1) or fallback not in ('pooled','evidence_shared'):
            raise ValueError('Unsupported process architecture')
        self.depth, self.fields, self.enabled = depth, fields, True
        self.n_genes = len(basis)
        self.activities_encoder = DirectActivities(graph, basis.device)
        if depth:
            from rico.domain.shared_program.archive.propagation import PropagatedActivities
            self.activities_encoder = PropagatedActivities(graph, basis.device)
        nodes = np.flatnonzero(np.isin(graph['state_ids'],graph.get('process_ids',[])) | (graph['process_group'] >= 0))
        groups = graph['process_group'][nodes].copy()
        groups[groups < 0] = int(graph['process_group'].max())+1
        unique, inverse = np.unique(groups, return_inverse=True)
        for name, value in (('process_nodes',nodes), ('pool_index',inverse), ('pool_count',np.bincount(inverse).astype(np.float32))):
            self.register_buffer(name, torch.as_tensor(value, device=basis.device), persistent=False)
        self.register_buffer('basis', basis.detach().clone())
        self.register_buffer('field_scale', basis.new_ones(()))
        self.U = nn.Parameter(basis.new_zeros(len(unique), rank))
        self.A = nn.Parameter(basis.new_zeros(basis.shape[1], rank))
        self.fallback = fallback
        if fallback == 'evidence_shared':
            from rico.domain.shared_program.archive.fallback import process_descriptors
            descriptors = process_descriptors(graph, nodes)
            self.register_buffer('descriptors', torch.as_tensor(descriptors, device=basis.device))
            self.fallback_map = nn.Sequential(nn.Linear(descriptors.shape[1],64,device=basis.device),
                nn.SiLU(), nn.Linear(64,rank,bias=False,device=basis.device))
            nn.init.zeros_(self.fallback_map[-1].weight)

    def states(self, queries):
        encoder = self.activities_encoder
        if self.depth:
            return encoder.states(queries, seed=encoder.process_seed(queries), depth=self.depth)
        return encoder(queries)

    def activities(self, queries):
        states = self.states(queries).index_select(1,self.process_nodes)
        pooled = states.new_zeros(len(states),len(self.pool_count)).index_add(1,self.pool_index,states)/self.pool_count
        return F.normalize(pooled,dim=1,eps=1e-8)

    def coefficients(self, queries):
        state = self.states(queries).index_select(1,self.process_nodes)
        pooled = state.new_zeros(len(state),len(self.pool_count)).index_add(1,self.pool_index,state)/self.pool_count
        z = F.normalize(pooled,dim=1,eps=1e-8)@self.U
        if self.fallback == 'evidence_shared':
            # The same map learns on supported and unsupported processes.
            weights = state/state.abs().sum(1,keepdim=True).clamp_min(1.)
            z = z + weights@self.fallback_map(self.descriptors)
        return z

    def gene_basis(self):
        loadings = self.basis@self.A
        return self.loading_conditioner(loadings) if hasattr(self,'loading_conditioner') else loadings

    def forward_with_basis(self, queries, v):
        if not self.enabled:
            return v.new_zeros(len(queries), self.n_genes, self.fields)
        z = self.coefficients(queries)
        if self.fields == 1:
            raw = (z@v.T)[...,None]
        elif self.fields == z.shape[1]+1:
            raw = torch.cat(((z@v.T)[...,None],z[:,None,:]*v[None,:,:]),-1)
        else:
            partial = torch.stack([z[:,k::8]@v[:,k::8].T for k in range(8)],-1)
            helmert = z.new_zeros(8,7)
            for k in range(1,8):
                helmert[:k,k-1] = 1/math.sqrt(k*(k+1))
                helmert[k,k-1] = -k/math.sqrt(k*(k+1))
            raw = torch.cat(((z@v.T)[...,None],partial@helmert),-1)
        rms = raw.square().mean(1,keepdim=True).clamp_min(1e-20).sqrt()
        return raw/torch.maximum(rms,self.field_scale)

    def forward(self, queries):
        return self.forward_with_basis(queries,self.gene_basis())

    @torch.no_grad()
    def constrain(self):
        for w in (self.U,self.A):
            w.div_((spectral(w)/1.5).clamp_min(1.))
