"""Outcome-free typed biological states inside the resident response encoder."""
from contextlib import contextmanager
from dataclasses import replace
import math
import torch
from torch import nn
from torch.nn import functional as F
from rico.domain.direct_identity_metric import DirectIdentityMetricStudent
from rico.domain.shared_program.archive.biological import proxy_pack


class UnifiedMetricStudent(DirectIdentityMetricStudent):
    def __init__(self, core, width):
        nn.Module.__init__(self)
        self.core=core;self.width=width;self.graph_enabled=True
        device=next(core.parameters()).device;size=128+width
        self.matrix=nn.Parameter(torch.eye(size,device=device))
        self.log_temperature=nn.Parameter(torch.tensor(math.log(.115),device=device))
        self.register_buffer('eye',torch.eye(size,device=device))

    def embed(self,response,identity):
        if response.shape[1]!=128 or identity.shape[1]!=self.width:raise ValueError('Unified metric dimensions differ')
        value=torch.cat((F.normalize(response,dim=1),F.normalize(identity,dim=1)),1)
        return F.normalize(F.linear(value,self.matrix),dim=1)

    def penalty(self):
        return .1*(self.matrix.T@self.matrix-self.eye).square().sum()/len(self.eye)


class UnifiedBiologicalGraph(nn.Module):
    """Explicit gene, external-partner, region and annotation nodes; three updates.

    Relations have fixed row-normalized weights. No perturbation outcomes,
    Family64, Interaction112 or gene-ID parameters enter this computation.
    """
    def __init__(self,inputs,text,width,annotation_mode='graph'):
        super().__init__();self.annotation_mode=annotation_mode;self.width=width;self.gene_count=len(inputs['gene_hgnc_ids'])
        self.region_start=inputs['region_start'];self.annotation_start=inputs['annotation_start'];self.nodes=inputs['node_count']
        device=text.device
        self.register_buffer('gene_text',text.clone())
        self.text_projection=nn.Linear(64,width,bias=False,device=device)
        self.region_projection=nn.Linear(64,width,bias=False,device=device)
        self.register_buffer('ppi_attributes',inputs['ppi_attributes'].clone())
        self.ppi_projection=nn.Linear(self.ppi_attributes.shape[1],width,bias=False,device=device)
        self.annotation=nn.Parameter(torch.empty(inputs['annotation_count'],width,device=device))
        nn.init.normal_(self.annotation,std=1/math.sqrt(width))
        self.gene_type=nn.Parameter(torch.zeros(width,device=device))
        self.external_type=nn.Parameter(torch.zeros(width,device=device))
        self.operators=nn.ModuleList([nn.ModuleDict({name:nn.Linear(width,width,bias=False,device=device) for name in inputs['relations']}) for _ in range(3)])
        self.annotation_relations=('hgnc','go_mf','go_bp','go_cc','keyword')
        if annotation_mode=='flat':
            for layer in self.operators:
                for name in self.annotation_relations:layer['gene_to_'+name].requires_grad_(False)
        self.norms=nn.ModuleList([nn.LayerNorm(width,device=device) for _ in range(3)])
        self._adjacency={};self._destinations={}
        degree=torch.zeros(self.nodes,device=device)
        for name,relation in inputs['relations'].items():
            # Serialized topology is CSR; dense CUDA multiplication gives deterministic forwards.
            dst=relation['destinations'];src=relation['sources']
            self._destinations[name]=dst
            self._adjacency[name]=(src,torch.sparse_csr_tensor(relation['crow'],relation['col'],relation['value'],
                size=(len(dst),len(src)),device=device,check_invariants=True).to_dense())
            degree[dst]+=1
        self.register_buffer('relation_count',degree.clamp_min(1)[:,None])

    def forward(self,regions):
        genes=self.text_projection(self.gene_text)+self.ppi_projection(self.ppi_attributes)+self.gene_type
        external=self.external_type.expand(self.region_start-self.gene_count,-1)
        h=torch.cat((genes,external,self.region_projection(regions),self.annotation),0)
        if h.shape!=(self.nodes,self.width):raise ValueError('Unified node-state shape mismatch')
        for operators,norm in zip(self.operators,self.norms):
            aggregate=torch.zeros_like(h)
            for name,operator in operators.items():
                if self.annotation_mode=='flat' and name in {'gene_to_'+t for t in self.annotation_relations}:continue
                src,adjacency=self._adjacency[name]
                message=operator(adjacency@h[src])
                aggregate=aggregate.index_add(0,self._destinations[name],message)
            h=norm(h+F.silu(aggregate/self.relation_count))
            if self.annotation_mode=='flat':
                # Flat typed memberships: annotation inputs never receive gene messages.
                # Shared PPI/regulatory updates still propagate the pooled inputs.
                h=torch.cat((h[:self.annotation_start],self.annotation),0)
        return h[:self.gene_count]

