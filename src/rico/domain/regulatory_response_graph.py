"""Gene/region heterogeneous response graph with exact query response exclusion.

Region latents are evidence embeddings, never measured perturbation responses.
Occupancy and cis links have separately learned reverse computational relations.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.domain.joint_response_graph import (
    RELATIONS as GENE_RELATIONS, JointResponseCore, JointLayer, RelationAttention,
    incoming_softmax, named_seed,
)

RELATIONS=GENE_RELATIONS+('occupancy_to_region','region_to_regulator','region_to_gene','gene_to_region')


class RegulatoryEpisodes:
    def __init__(self, original, assets):
        self.original=original;self.base=original.base;self.assets=original.assets
        self.n=original.n;self.row=original.row;self.values=original.values
        self.similarity=original.similarity;self.roots=original.roots;self.text=original.text
        self.ordinary_top=original.ordinary_top;self.regulatory=assets
        self.gene_count=len(self.row);self.region_count=len(assets['profiles'])
        empty=lambda:(np.empty(0,np.int64),np.empty(0,np.float32),np.empty(0,np.int64))
        self.adjacency=[list(v)+[empty() for _ in range(4)] for v in original.adjacency]
        self.adjacency.extend([[empty() for _ in RELATIONS] for _ in range(self.region_count)])
        # Edge feature indices live in one common table; gene-only relations use -1.
        buffers={r:[] for r in range(8,12)}
        for i,(gene,region) in enumerate(zip(assets['occupancy_gene'],assets['occupancy_region'])):
            rid=self.gene_count+int(region);gene=int(gene)
            buffers[8].append((gene,rid,i));buffers[9].append((rid,gene,i))
        offset=len(assets['occupancy_gene'])
        for i,(gene,region) in enumerate(zip(assets['edge_genes'],assets['edge_regions'])):
            rid=self.gene_count+int(region);gene=int(gene)
            buffers[10].append((rid,gene,offset+i));buffers[11].append((gene,rid,offset+i))
        for relation,rows in buffers.items():
            by_destination={}
            for src,dst,pair in rows:by_destination.setdefault(dst,[]).append((src,pair))
            for dst,edges in by_destination.items():
                nodes,pairs=map(np.asarray,zip(*edges))
                self.adjacency[dst][relation]=(nodes.astype(np.int64),np.full(len(edges),1/len(edges),np.float32),pairs.astype(np.int64))
        self.plans=[self._plan(root) for root in range(self.gene_count)]
        self.cache={}

    def _plan(self,root):
        first=sorted({root}.union(*(set(e[0].tolist()) for e in self.adjacency[root])))
        leaves=sorted(set(first).union(*(set(e[0].tolist()) for v in first for e in self.adjacency[v])))
        leaf_lookup={v:i for i,v in enumerate(leaves)};first_lookup={v:i for i,v in enumerate(first)}
        edge1=[];edge2=[]
        for relation in range(len(RELATIONS)):
            es=[];ed=[];ew=[];ea=[]
            for dst,node in enumerate(first):
                src,weight,pair=self.adjacency[node][relation]
                es.extend(leaf_lookup[int(v)] for v in src);ed.extend([dst]*len(src));ew.extend(weight);ea.extend(pair)
            edge1.append((np.asarray(es,np.int64),np.asarray(ed,np.int64),np.asarray(ew,np.float32),np.asarray(ea,np.int64)))
            src,weight,pair=self.adjacency[root][relation]
            edge2.append((np.array([first_lookup[int(v)] for v in src],np.int64),np.zeros(len(src),np.int64),weight,pair))
        return dict(nodes=np.array(leaves,np.int64),first=np.array([leaf_lookup[v] for v in first],np.int64),
                    root=first_lookup[root],edges=(edge1,edge2))

    def hide(self,idx,generator):return self.original.hide(idx,generator)

    def descriptor(self,roots,hidden=None,values=None):return dict(roots=roots,hidden=hidden,values=values)

    def build(self,idx,hidden=None,values=None):return self.descriptor(self.roots['fit'][idx],hidden,values)

    @torch.no_grad()
    def prepare(self,roots,hidden=None,values=None):
        key=tuple(roots.detach().cpu().tolist())
        if hidden is None and values is None and key in self.cache:return self.cache[key]
        device=roots.device;plans=[self.plans[v] for v in key]
        node_off=np.r_[0,np.cumsum([len(p['nodes']) for p in plans])]
        first_off=np.r_[0,np.cumsum([len(p['first']) for p in plans])]
        def tensor(parts):return torch.from_numpy(np.concatenate(parts)).to(device)
        nodes=tensor([p['nodes'] for p in plans])
        owner=tensor([np.full(len(p['nodes']),i,np.int64) for i,p in enumerate(plans)])
        first=tensor([p['first']+node_off[i] for i,p in enumerate(plans)])
        root_first=torch.tensor([p['root']+first_off[i] for i,p in enumerate(plans)],device=device)
        layers=[]
        for layer in (0,1):
            rels=[];source_off=node_off if layer==0 else first_off
            dest_off=first_off if layer==0 else np.arange(len(plans))
            for relation in range(len(RELATIONS)):
                rels.append(tuple(tensor([p['edges'][layer][relation][k]+(source_off[i] if k==0 else dest_off[i] if k==1 else 0)
                    for i,p in enumerate(plans)]) for k in range(4)))
            layers.append(rels)
        values=self.values if values is None else values
        top=self.ordinary_top if hidden is None else self.similarity.masked_fill(hidden[None],-torch.inf).topk(17,dim=-1)
        gene_positions=torch.nonzero(nodes<self.gene_count).flatten();gnodes=nodes[gene_positions]
        query_row=self.row[roots][owner[gene_positions]];seed_parts=[];obs_parts=[]
        for start in range(0,len(gnodes),4096):
            ns=gnodes[start:start+4096];qr=query_row[start:start+4096]
            candidates=top.indices[ns];scores=top.values[ns]
            valid=(candidates!=qr[:,None])|(qr[:,None]<0)
            position=torch.arange(17,device=device).expand_as(candidates)
            select=position.masked_fill(~valid,18).topk(16,largest=False,sorted=True).indices
            donors=candidates.gather(-1,select);logits=scores.gather(-1,select)
            assert torch.isfinite(logits).all()
            assert not ((donors==qr[:,None])&(qr[:,None]>=0)).any()
            if hidden is not None:assert not hidden[donors].any()
            proxy=((logits/.18).softmax(-1)[...,None]*values[donors]).sum(1)
            row=self.row[ns];observed=(row>=0)&(row!=qr)
            if hidden is not None:observed &= ~hidden[row.clamp_min(0)]
            seed_parts.append(torch.where(observed[:,None],values[row.clamp_min(0)],proxy));obs_parts.append(observed)
        observed=torch.cat(obs_parts);seed=values.new_zeros((len(nodes),64));text=torch.zeros_like(seed)
        seed[gene_positions]=torch.cat(seed_parts);text[gene_positions]=self.text[gnodes]*(~observed)[:,None]
        region_positions=torch.nonzero(nodes>=self.gene_count).flatten()
        unique_regions,inverse_regions=torch.unique(nodes[region_positions]-self.gene_count,return_inverse=True)
        result=dict(seed=seed,text=text,nodes=nodes,owner=owner,first=first,root_first=root_first,edges=layers,
            region_positions=region_positions,unique_regions=unique_regions,inverse_regions=inverse_regions)
        # Cache the repeated ordinary LOO packs; withheld packs are never cached.
        if hidden is None and values is self.values:self.cache[key]=result
        return result


class RegionEncoder(nn.Module):
    def __init__(self,seed,scale):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed,'regulatory/region_encoder'))
            self.atac=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.LayerNorm(32))
            self.histone=nn.Sequential(nn.Linear(160,32),nn.SiLU(),nn.LayerNorm(32))
            self.binding=nn.Sequential(nn.Linear(4896,32),nn.SiLU(),nn.LayerNorm(32))
            self.measured=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.LayerNorm(32))
            self.fusion=nn.Sequential(nn.Linear(129,64),nn.SiLU(),nn.LayerNorm(64))
            self.log_scale=nn.Parameter(torch.tensor(math.log(scale)))

    def forward(self,profile,measured,available):
        mask=available[:,None].to(profile.dtype)
        a=self.atac(profile[:,0])*mask
        h=self.histone(profile[:,1:11].flatten(1))*mask
        b=self.binding(profile[:,11:].flatten(1))*mask
        m=self.measured(measured)
        value=self.fusion(torch.cat([a,h,b,m,mask],1))*self.log_scale.exp()
        return value,dict(AG_ATAC_embedding=a,AG_histone_embedding=h,AG_binding_embedding=b,measured_embedding=m,region_embedding=value)


class RegulatoryAttention(RelationAttention):
    def forward(self,source,target,edge,support,eta):
        # support is an already bounded edge gate; this preserves singleton gates.
        return super().forward(source,target,edge,support-1,eta)


class RegulatoryLayer(JointLayer):
    def __init__(self,seed,layer):
        super().__init__(seed,layer)
        for relation in RELATIONS[8:]:self.messages[relation]=RegulatoryAttention(seed,f'layer{layer}/{relation}')
        previous=self.gate.detach().clone()
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed,f'layer{layer}/regulatory_combination'))
            extra=torch.randn(4,128)*(.001/math.sqrt(128))
        self.gate=nn.Parameter(torch.cat([previous,extra],0))

    def forward(self,source,target,edges,active,support,eta,capture=False):
        messages=[];present=[];attention={}
        for i,relation in enumerate(RELATIONS):
            if active[i]:
                m,p,d=self.messages[relation](source,target,edges[i],support if i>=8 else None,eta)
            else:m,p,d=torch.zeros_like(target),torch.zeros(len(target),device=target.device,dtype=torch.bool),None
            messages.append(m);present.append(p)
            if capture and d is not None:attention[relation]=d
        message=torch.stack(messages,1);mask=torch.stack(present,1)
        score=(target[:,None,:]*self.gate[:,:64]).sum(-1)+(message*self.gate[:,64:]).sum(-1)
        score=score.masked_fill(~mask,-torch.inf);score=torch.where(mask.any(1,keepdim=True),score,torch.zeros_like(score))
        weight=score.softmax(1)*mask;contribution=weight[...,None]*message
        blend=self.mix_logit.sigmoid()*mask.any(1,keepdim=True)
        output=(1-blend)*self.self_projection(target)+blend*contribution.sum(1)
        return output,dict(message=message,relation_weight=weight,contribution=contribution,output=output,attention=attention)


class RegulatoryResponseCore(JointResponseCore):
    def __init__(self,base,episode,seed,arm,chunk):
        super().__init__(base,episode,seed,'hetero',chunk)
        device=base.graph_input.weight.device;self.active=[True]*len(RELATIONS)
        self.layers=nn.ModuleList([RegulatoryLayer(seed,i) for i in range(2)]).to(device)
        scale=float(episode.values.square().mean().sqrt())
        self.region_encoder=RegionEncoder(seed,scale).to(device)
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed,'regulatory/edge_encoder'))
            self.cis_encoder=nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,1)).to(device)
            self.occupancy_encoder=nn.Sequential(nn.Linear(51,32),nn.SiLU(),nn.Linear(32,1)).to(device)
            for head in (self.cis_encoder,self.occupancy_encoder):
                nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
        self.eta.data.fill_(1.);self.arm=arm

    def graph_parameters(self):
        return super().graph_parameters()+list(self.region_encoder.parameters())+list(self.cis_encoder.parameters())+list(self.occupancy_encoder.parameters())

    def one(self,pack,capture=False):
        assets=self.episode.regulatory;idx=pack['unique_regions']
        profile=assets['profiles'][idx];measured=assets['measured'][idx]
        if self.arm=='regulatory_flat':profile=torch.zeros_like(profile)
        if capture:profile=profile.detach().requires_grad_(True);measured=measured.detach().requires_grad_(True)
        encoded,fields=self.region_encoder(profile,measured,assets['availability'][idx])
        text=self.text_projection(pack['text']);initial=pack['seed']+text
        initial=initial.index_add(0,pack['region_positions'],encoded[pack['inverse_regions']])
        occupancy=assets['occupancy_profiles']
        if self.arm=='regulatory_flat':occupancy=torch.cat([torch.zeros_like(occupancy[:,:48]),occupancy[:,48:]],1)
        if capture:occupancy=occupancy.detach().requires_grad_(True)
        gate=2*torch.cat([self.occupancy_encoder(occupancy),self.cis_encoder(assets['edge_features'])]).squeeze(-1).sigmoid()
        first,d1=self.layers[0](initial,initial[pack['first']],pack['edges'][0],self.active,gate,self.eta,capture)
        graph,d2=self.layers[1](first,first[pack['root_first']],pack['edges'][1],self.active,gate,self.eta,capture)
        if capture:
            fields.update(AG_ATAC_input=profile[:,:1],AG_histone_input=profile[:,1:11],AG_binding_input=profile[:,11:],
                AG_profiles=profile,AG_occupancy_profiles=occupancy,measured_input=measured,regulatory_edge_gate=gate,GenePT_addition=text,initial=initial,graph=graph,
                layer0_message=d1['message'],layer0_weights=d1['relation_weight'],layer0_contribution=d1['contribution'],
                layer1_message=d2['message'],layer1_weights=d2['relation_weight'],layer1_contribution=d2['contribution'])
            for value in fields.values():
                if value.requires_grad:value.retain_grad()
            self.records.append(dict(fields=fields,attention=(d1['attention'],d2['attention'])))
        return graph

    def constrain(self):
        super().constrain()
        with torch.no_grad():self.region_encoder.log_scale.clamp_(-7,2)
