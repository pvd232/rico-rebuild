"""AG/TF-conditioned program loadings and matched zero/shuffled controls."""
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rico.domain.shared_program.programs import spectral


def array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


class RegulatoryLoadings(nn.Module):
    def __init__(self, graph, core, rank, mode, seed):
        super().__init__()
        if mode not in ('real','zero','shuffled'):
            raise ValueError('Invalid regulatory loading control')
        self.mode = mode
        object.__setattr__(self,'_core',core)
        r = core.episode.regulatory
        axis = {str(h):i for i,h in enumerate(graph['output_hgnc'])}
        gene = np.array([axis.get(str(h),-1) for h in r['hgnc_ids']])
        target = gene[array(r['edge_genes'])]
        regions = array(r['edge_regions'])
        keep = (target >= 0) & array(r['availability'])[regions].astype(bool)
        device = next(core.parameters()).device
        n = len(axis)
        ag_gene, ag_region = target[keep], regions[keep]
        count = np.bincount(ag_gene,minlength=n).astype(np.float32)
        names = list(map(str,graph['output_relations']))
        wanted = ['curated_signed_positive','curated_signed_negative','curated_unsigned']
        source = sorted(set(np.concatenate([graph[f'output_{names.index(k)}_index'][0] for k in wanted])))
        lookup = {s:i for i,s in enumerate(source)}
        profile = np.zeros((n,3*len(source)),np.float32)
        for role,name in enumerate(wanted):
            k=names.index(name)
            for src,dst,w in zip(*graph[f'output_{k}_index'],graph[f'output_{k}_weight']):
                profile[dst,role*len(source)+lookup[src]] += abs(w)
        degree = (profile != 0).sum(1)
        profile /= np.abs(profile).sum(1,keepdims=True).clip(1)
        availability = np.stack((count>0,degree>0),1)
        strata = defaultdict(list)
        for i in range(n):
            strata[(tuple(availability[i]),int(np.log2(max(count[i],1))),int(np.log2(max(degree[i],1))))].append(i)
        rng = np.random.default_rng(seed+88103)
        permutation = np.arange(n)
        for rows in strata.values():
            if len(rows)>1:
                order = rng.permutation(rows);permutation[order] = np.roll(order,1)
        informative = availability.any(1)
        self.shuffled_informative_genes = int(((permutation != np.arange(n)) & informative).sum())
        if mode == 'shuffled' and self.shuffled_informative_genes == 0:
            raise ValueError('Regulatory shuffle has no informative moved genes')
        for name,value in (('ag_gene',ag_gene),('ag_region',ag_region),('count',count),
                ('tf_profile',profile),('availability',availability.astype(np.float32)),('permutation',permutation)):
            self.register_buffer(name,torch.as_tensor(value,device=device),persistent=False)
        self.tf_projection = nn.Linear(profile.shape[1],32,bias=False,device=device)
        self.conditioner = nn.Sequential(nn.Linear(rank+98,64,device=device),nn.SiLU(),nn.Linear(64,rank,device=device))
        nn.init.zeros_(self.conditioner[-1].weight);nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, loadings):
        if self.mode == 'zero':
            context = loadings.new_zeros(len(loadings),98)
        else:
            encoded,_ = self._core.all_evidence()
            ag = encoded.new_zeros(len(loadings),64).index_add(0,self.ag_gene,encoded[self.ag_region])
            ag = F.normalize(ag/self.count[:,None].clamp_min(1.),dim=1,eps=1e-8)
            tf = self.tf_projection(self.tf_profile)
            context = torch.cat((ag,tf,self.availability),1)
            if self.mode == 'shuffled':
                context = context[self.permutation]
        raw = loadings + self.conditioner(torch.cat((loadings,context),1))
        return raw/(spectral(raw)/1.5).clamp_min(1.)
