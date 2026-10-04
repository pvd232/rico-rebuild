"""Isolated representations for the frozen final RICO ablation protocol."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from rico.domain.archive.shared_process_programs import ProcessPrograms, ProgramSharedDecoder


def spectral(w):
    return torch.linalg.eigvalsh(w.T @ w)[-1].clamp_min(0).sqrt()


class FinalPrograms(ProcessPrograms):
    def __init__(self, base, graph, spec, assets, core):
        super().__init__(base, graph, spec['rank'],
            assets['rewired_nodes'] if spec['assignments'] == 'rewired' else None)
        self.spec = dict(spec)
        self.program_depth = spec['depth']
        self.program_enabled = spec['program_enabled']
        self.base.enabled = False
        self.base.execution = 'fused'
        # The core belongs to the model, not this module's parameter tree.
        object.__setattr__(self, '_core', core)
        self.kind = spec['basis']
        self.fields = spec.get('program_fields', 1)
        self.outputs = (*base.outputs, *['program_' + str(i) for i in range(self.fields)])
        self.register_buffer('child_index', assets['children'] if spec.get('grouping') else
                             torch.empty(0, dtype=torch.long, device=self.U.device))
        if self.child_index.numel():
            self.U = nn.Parameter(self.U.new_zeros(len(self.pool_count) + len(self.child_index), spec['rank']))
        if self.kind == 'span_of_fixed_B':
            del self.V
            self.register_buffer('Q', assets['Q'])
            self.C = nn.Parameter(self.Q.new_zeros(self.Q.shape[1], spec['rank']))
        if self.kind == 'gene_conditioner':
            for name in ('ag_gene', 'ag_region', 'ag_count', 'ag_scale', 'tf_profile', 'availability', 'context_permutation'):
                self.register_buffer(name, assets[name])
            self.tf_projection = nn.Linear(self.tf_profile.shape[1], 32, bias=False, device=self.U.device)
            self.conditioner = nn.Sequential(nn.Linear(226, 64, device=self.U.device), nn.SiLU(),
                                             nn.Linear(64, 128, device=self.U.device))
            nn.init.zeros_(self.conditioner[-1].weight)
            nn.init.zeros_(self.conditioner[-1].bias)
        if self.fields == 8:
            helmert = self.U.new_zeros(8, 7)
            for k in range(1, 8):
                helmert[:k, k-1] = 1 / math.sqrt(k * (k+1))
                helmert[k, k-1] = -k / math.sqrt(k * (k+1))
            self.register_buffer('helmert', helmert)
            self.register_buffer('contrast_scale', self.U.new_ones(7))

    def pool_states(self, state):
        s = state.index_select(1, self.process_nodes)
        parent = s.new_zeros(len(s), len(self.pool_count)).index_add(1, self.pool_index, s) / self.pool_count
        pooled = F.normalize(parent, dim=1, eps=1e-8)
        if not self.child_index.numel():
            return pooled
        ix = self.child_index
        group = self.pool_index[ix]
        deviation = (s[:, ix] - parent[:, group]) / self.pool_count[group].sqrt()
        return torch.cat((pooled, .25 * F.normalize(deviation, dim=1, eps=1e-8)), 1)

    def gene_basis(self):
        if self.kind == 'span_of_fixed_B':
            return self.Q @ self.C
        if self.kind != 'gene_conditioner':
            return self.V
        if self.spec.get('regulatory_feature_values') == 'zero':
            ag = self.V.new_zeros(self.n_genes, 64)
            tf = self.V.new_zeros(self.n_genes, 32)
        else:
            encoded, _ = self._core.all_evidence()
            ag = encoded.new_zeros(self.n_genes, 64).index_add(0, self.ag_gene, encoded[self.ag_region])
            ag = ag / self.ag_count[:, None].clamp_min(1)
            ag = ag / self.ag_scale.clamp_min(1e-8)
            tf = self.tf_projection(self.tf_profile)
            if self.spec['id'] == 'A12':
                ag, tf = ag[self.context_permutation], tf[self.context_permutation]
        raw = self.V + self.conditioner(torch.cat((self.V, ag, tf, self.availability), 1))
        # Bound the realized map, including gradients through AG and TF context.
        # This also covers intervening core updates; bounding E alone is insufficient.
        return raw / (spectral(raw) / 1.5).clamp_min(1)

    def raw_fields(self, x, v):
        z = x @ self.U
        aggregate = z @ v.T
        if self.fields == 1:
            return aggregate[..., None]
        partial = torch.stack([z[:, k::8] @ v[:, k::8].T for k in range(8)], -1)
        return torch.cat((aggregate[..., None], partial @ self.helmert), -1)

    def forward_with_basis(self, queries, v):
        old = self.field_scale.new_zeros(len(queries), self.n_genes, len(self.base.outputs))
        if self.enabled and self.program_enabled:
            raw = self.raw_fields(self.activities(queries), v)
            rms = raw.square().mean(1, keepdim=True).clamp_min(1e-20).sqrt()
            floors = (self.field_scale[None] if self.fields == 1 else
                      torch.cat((self.field_scale[None], self.contrast_scale)))
            fields = raw / torch.maximum(rms, floors[None, None])
        else:
            fields = old.new_zeros(len(queries), self.n_genes, self.fields)
        return torch.cat((old, fields), -1)

    def forward(self, queries):
        return self.forward_with_basis(queries, self.gene_basis())

    @torch.no_grad()
    def constrain(self):
        for w in (self.U, self.C if self.kind == 'span_of_fixed_B' else self.V):
            w.div_((spectral(w) / 1.5).clamp_min(1))


class MultiProgramDecoder(ProgramSharedDecoder):
    """One L1 gain budget across the aggregate and seven bounded contrasts."""
    def budget(self, gain):
        return torch.cat((gain[:13] / gain[:13].abs().sum().clamp_min(1),
                          gain[13:] / gain[13:].abs().sum().clamp_min(1)))

    @classmethod
    @torch.no_grad()
    def expand_program(cls, old):
        new = cls(old.basis, 21, old.width)
        oldstate, state = old.state_dict(), new.state_dict()
        for name, value in oldstate.items():
            if name == 'input.weight': state[name][:, :value.shape[1]].copy_(value)
            elif name in ('activity_gain', 'activity_cap'): state[name][:len(value)].copy_(value)
            else: state[name].copy_(value)
        new.load_state_dict(state)
        new.input.weight[:, -7:] = old.input.weight[:, -1:]
        new.activity_gain[-7:] = 0
        new.activity_cap[-7:] = old.activity_cap[-1]
        new.execution = 'contracted'
        return new
