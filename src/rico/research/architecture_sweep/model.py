"""First-class perturbation representation and gene-response model ablations.

No source I/O or response-label preprocessing lives in this module. Regulatory
sign constraints apply to the named TF-to-target readout, not arbitrary latent
coordinates. Sparse selectors act BEFORE induced-graph propagation.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
from typing import Any
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    representation: str = 'mlp'
    head: str = 'retrieval'
    alphagenome: str = 'off'
    hidden: int = 128
    identity_dim: int = 64
    block_hidden: int = 32
    depth: int = 2
    dropout: float = .1
    selector: str = 'none'
    budget: int = 16
    sign_mode: str = 'signed'
    recurrent: bool = False
    relation_mode: str = 'typed'
    learning_rate: float = .0003
    weight_decay: float = .001
    mse_weight: float = .25
    updates: int = 600
    warmup_updates: int = 100
    patience: int = 160
    evaluation_every: int = 20
    replicate: str = 'a'
    edge_attention: bool = False
    family_skip: bool = False
    activity_mode: str = 'head'
    free_programs: int = 0

    @property
    def name(self) -> str:
        return '__'.join((self.representation, self.head, self.alphagenome,
                         self.selector, str(self.budget), self.sign_mode,
                         'recurrent' if self.recurrent else 'activity',
                         self.relation_mode, self.replicate,
                         'edges' if self.edge_attention else 'fixed',
                         'family_skip' if self.family_skip else 'new_identity',self.activity_mode,
                         'programs'+str(self.free_programs)))

    def record(self) -> dict:
        return asdict(self)


class BlockEncoder(nn.Module):
    def __init__(self, widths: list[int], cfg: Config):
        super().__init__()
        self.linear = cfg.representation == 'linear'
        self.blocks = nn.ModuleList()
        for width in widths:
            if self.linear:
                self.blocks.append(nn.Identity())
            else:
                self.blocks.append(nn.Sequential(nn.Linear(width, cfg.block_hidden),
                    nn.LayerNorm(cfg.block_hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.block_hidden, cfg.block_hidden)))
        width = sum(widths) if self.linear else len(widths)*cfg.block_hidden
        self.fuse = (nn.Linear(width, cfg.hidden) if self.linear else
                     nn.Sequential(nn.Linear(width, cfg.hidden), nn.LayerNorm(cfg.hidden),
                                   nn.GELU(), nn.Dropout(cfg.dropout)))

    def forward(self, blocks: list[torch.Tensor]) -> torch.Tensor:
        return self.fuse(torch.cat([layer(x) for layer,x in zip(self.blocks,blocks)],dim=-1))


class TypedLayer(nn.Module):
    def __init__(self, hidden: int, n_relations: int, dropout: float, edge_attention: bool=False):
        super().__init__()
        self.edge_attention = edge_attention
        if edge_attention:
            self.edge_query=nn.ModuleList([nn.Linear(hidden,16,bias=False) for _ in range(n_relations)])
            self.edge_key=nn.ModuleList([nn.Linear(hidden,16,bias=False) for _ in range(n_relations)])
        self.self_map = nn.Linear(hidden,hidden)
        self.messages = nn.ModuleList([nn.Linear(hidden,hidden,bias=False) for _ in range(n_relations)])
        self.gates = nn.Linear(hidden,n_relations)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self,h:torch.Tensor,adj:list[torch.Tensor],node_gate:torch.Tensor|None=None):
        gate = torch.softmax(self.gates(h),dim=-1)
        result = self.self_map(h)
        for i,(operator,mapping) in enumerate(zip(adj,self.messages)):
            if h.ndim==2:
                if self.edge_attention:
                    sparse=operator.to_sparse_coo().coalesce()
                    row,col=sparse.indices();prior=sparse.values()
                    q=self.edge_query[i](h);k=self.edge_key[i](h)
                    score=(q[row]*k[col]).sum(-1)/4.+prior.clamp_min(1e-12).log()
                    maximum=score.new_full((len(h),),-1e9).scatter_reduce(0,row,score,reduce='amax',include_self=True)
                    exp=(score-maximum[row]).exp()
                    den=exp.new_zeros(len(h)).index_add(0,row,exp)
                    prob=exp/den[row].clamp_min(1e-12)
                    weighted=torch.sparse_coo_tensor(sparse.indices(),prob,sparse.shape).coalesce()
                    aggregate=torch.sparse.mm(weighted,h)
                else:
                    aggregate = torch.sparse.mm(operator,h) if operator.layout!=torch.strided else operator@h
            else:
                a = operator
                if node_gate is not None:
                    a = a*node_gate.unsqueeze(1)*node_gate.unsqueeze(2)
                if self.edge_attention:
                    q=self.edge_query[i](h);k=self.edge_key[i](h)
                    score=(q@k.transpose(-1,-2))/4.+a.clamp_min(1e-12).log()
                    score=score.masked_fill(a<=0,-1e9)
                    a=torch.softmax(score,dim=-1)*(a>0)
                mass=a.sum(-1,keepdim=True)
                a=a/torch.where(mass>0,mass,torch.ones_like(mass))
                aggregate = a@h
            result = result+gate[...,i:i+1]*mapping(aggregate)
        result = self.norm(h+self.dropout(F.gelu(result)))
        return result if node_gate is None else result*node_gate.unsqueeze(-1)


class ContextSelector(nn.Module):
    """Exactly K context slots, without replacement; root is always retained."""
    def __init__(self,hidden:int,budget:int):
        super().__init__()
        self.query = nn.Linear(hidden,hidden,bias=False)
        self.key = nn.Linear(hidden,hidden,bias=False)
        self.role = nn.Linear(hidden,1,bias=False)
        self.budget=budget

    def forward(self,h:torch.Tensor,valid:torch.Tensor,mode:str):
        root=h[:,0:1]
        logits=(self.query(root)*self.key(h)).sum(-1)/math.sqrt(h.shape[-1])+self.role(h).squeeze(-1)
        eligible=valid.clone();eligible[:,0]=False
        counts=eligible.sum(1); k=min(self.budget,h.shape[1]-1)
        logits=logits.masked_fill(~eligible,-1e9)
        soft=torch.softmax(logits,dim=-1)*eligible
        soft=soft/soft.sum(1,keepdim=True).clamp_min(1e-12)
        entropy=-(soft*soft.clamp_min(1e-12).log()).sum(-1)
        logp=logits.new_zeros(len(h));chosen=torch.zeros_like(logits)
        if mode=='all':
            chosen=eligible.to(logits.dtype)
        elif mode in ('rl','greedy','random'):
            available=eligible.clone()
            for step in range(k):
                active=counts>step
                current=logits.masked_fill(~available,-1e9)
                distribution=torch.distributions.Categorical(logits=current)
                if mode=='random':
                    # Fixed pseudo-random ranking supplied by the candidate node IDs.
                    rank=getattr(self,'random_rank',torch.arange(h.shape[1],device=h.device)[None,:].expand(len(h),-1))
                    index=rank.masked_fill(~available,-1).argmax(1)
                else:
                    index=distribution.sample() if mode=='rl' else current.argmax(1)
                logp=logp+distribution.log_prob(index)*active
                selected=F.one_hot(index,h.shape[1]).to(logits.dtype)*active[:,None]
                chosen=chosen+selected
                available=available & ~selected.bool()
        else:
            scores=logits
            if mode=='gumbel':
                u=torch.rand_like(logits).clamp_(1e-6,1-1e-6)
                scores=scores-torch.log(-torch.log(u))
            indices=scores.topk(k,dim=1).indices
            chosen.scatter_(1,indices,1.)
            chosen=chosen*eligible
            if mode=='gumbel':
                surrogate=(soft*k).clamp(max=1.)
                chosen=chosen.detach()+surrogate-surrogate.detach()
        root_gate=torch.zeros_like(chosen);root_gate[:,0]=1.
        return chosen+root_gate,logp,entropy


class RegulatoryReadout(nn.Module):
    """Named activity factorization with hard/soft/free signed-edge controls.

    The mask contains ONLY supported directed TF-target edges. A common FIT mean
    is supplied outside this module and is not claimed to be regulatory propagation.
    """
    def __init__(self,cfg:Config,n_regulators:int,edge_tf:torch.Tensor,edge_gene:torch.Tensor,
                 edge_sign:torch.Tensor,n_genes:int):
        super().__init__()
        self.cfg=cfg;self.n_genes=n_genes;self.n_regulators=n_regulators
        self.register_buffer('edge_tf',edge_tf)
        self.register_buffer('edge_gene',edge_gene)
        self.register_buffer('edge_sign',edge_sign)
        if cfg.sign_mode in ('free','soft'):
            initial=edge_sign*F.softplus(torch.tensor(-2.,device=edge_sign.device))
        else:initial=torch.full((len(edge_tf),),-2.,device=edge_sign.device)
        self.edge_magnitude=nn.Parameter(initial.clone())
        self.activity=nn.Sequential(nn.Linear(cfg.identity_dim,256),nn.GELU(),
                                   nn.Dropout(cfg.dropout),nn.Linear(256,n_regulators+cfg.free_programs))
        self.free_readout=nn.Parameter(torch.randn(cfg.free_programs,n_genes,device=edge_sign.device)*.001) if cfg.free_programs else None
        self.efficacy=nn.Sequential(nn.Linear(cfg.identity_dim,32),nn.GELU(),nn.Linear(32,1))
        self.rho_logit=nn.Parameter(torch.tensor(0.)) if cfg.recurrent else None
        incoming=torch.bincount(edge_gene,minlength=n_genes).clamp_min(1.).float().sqrt()
        self.register_buffer('edge_scale',incoming[edge_gene])

    def matrix(self):
        if self.cfg.sign_mode=='free':
            value=self.edge_magnitude
        elif self.cfg.sign_mode=='soft':
            value=self.edge_magnitude
        else:
            value=self.edge_sign*F.softplus(self.edge_magnitude)
        value=value/self.edge_scale
        matrix=value.new_zeros((self.n_regulators,self.n_genes))
        matrix=matrix.index_put((self.edge_tf,self.edge_gene),value)
        return torch.cat((matrix,self.free_readout),dim=0) if self.free_readout is not None else matrix

    def forward(self,z:torch.Tensor,root_regulator:torch.Tensor,regulator_graph:torch.Tensor|None=None):
        all_activity=torch.tanh(self.activity(z))
        activity=all_activity[:,:self.n_regulators]
        free_activity=all_activity[:,self.n_regulators:]
        eligible=root_regulator>=0
        index=root_regulator.clamp_min(0)
        own=F.one_hot(index,self.n_regulators).to(z.dtype)*eligible[:,None]
        negative=-F.softplus(self.efficacy(z))
        activity=activity*(1-own)+negative*own
        if self.cfg.activity_mode=='intervention':
            # For eligible TF interventions the exogenous drive is at the targeted
            # regulator ONLY. Non-TFs retain an explicitly unconstrained activity
            # head; unsigned PPI is never assigned invented regulatory polarity.
            activity=torch.where(eligible[:,None],negative*own,activity)
        if self.cfg.recurrent and regulator_graph is not None:
            drive=activity
            rho=.8*torch.sigmoid(self.rho_logit)
            for _ in range(6):
                activity=torch.tanh(drive+rho*(activity@regulator_graph))
                activity=activity*(1-own)+negative*own
        combined=torch.cat((activity,free_activity),dim=1)
        # One jointly learned factorization, not separate predictors or averaged
        # checkpoints. Only the named-TF columns claim signed local semantics.
        return combined@self.matrix(),combined

    def sign_penalty(self):
        if self.cfg.sign_mode=='soft':
            return F.relu(-self.edge_magnitude*self.edge_sign).square().mean()
        return self.edge_magnitude.new_zeros(())


class UpgradeModel(nn.Module):
    def __init__(self,cfg:Config,block_widths:list[int],relation_names:list[str],
                 n_regulators:int,edge_tf:torch.Tensor,edge_gene:torch.Tensor,
                 edge_sign:torch.Tensor,n_genes:int):
        super().__init__();self.cfg=cfg
        self.encoder=BlockEncoder(block_widths,cfg) if cfg.representation!='frozen_identity' else None
        self.relation_names=relation_names
        if cfg.representation=='regulatory':
            self.relation_indices=[i for i,r in enumerate(relation_names) if r.startswith('reg_')]
        elif cfg.representation=='heterogeneous':
            self.relation_indices=list(range(len(relation_names)))
        else:self.relation_indices=[]
        self.layers=nn.ModuleList([TypedLayer(cfg.hidden,len(self.relation_indices),cfg.dropout,cfg.edge_attention)
                                  for _ in range(cfg.depth)]) if self.relation_indices else nn.ModuleList()
        self.identity=nn.Linear(cfg.hidden,cfg.identity_dim) if self.encoder is not None else nn.Identity()
        self.identity_gain=nn.Parameter(torch.tensor(.1)) if cfg.family_skip else None
        self.condition=nn.Sequential(nn.Linear(cfg.identity_dim+20,cfg.identity_dim),nn.GELU()) if cfg.head!='retrieval' else None
        self.selector=ContextSelector(cfg.hidden,cfg.budget) if cfg.selector!='none' else None
        from rico.domain.hopfield.model import HopfieldEncoder
        self.clip=HopfieldEncoder(3*cfg.identity_dim,384,128) if cfg.head in ('retrieval','mixture') else None
        self.log_temperature=nn.Parameter(torch.tensor(math.log(.055))) if self.clip is not None else None
        self.reg=RegulatoryReadout(cfg,n_regulators,edge_tf,edge_gene,edge_sign,n_genes) if cfg.head in ('signed','mixture') else None
        target=(cfg.identity_dim+1)*256+(256+1)*n_regulators+len(edge_tf)+(cfg.identity_dim+1)*32+33
        target+=cfg.free_programs*(257+n_genes)
        d=max(4,round((target-n_genes)/(cfg.identity_dim+n_genes+1)))
        self.empirical=nn.Sequential(nn.Linear(cfg.identity_dim,d),nn.GELU(),nn.Dropout(cfg.dropout),
                                     nn.Linear(d,n_genes)) if cfg.head in ('empirical','mixture') else None
        if self.empirical is not None:
            nn.init.zeros_(self.empirical[-1].bias)
            nn.init.normal_(self.empirical[-1].weight,std=.001)
        self.expert_gate=nn.Linear(cfg.identity_dim,3) if cfg.head=='mixture' else None
        if self.expert_gate is not None:
            nn.init.zeros_(self.expert_gate.weight);nn.init.zeros_(self.expert_gate.bias)

    def encode(self,d:dict[str,Any],rows:torch.Tensor,mode:str|None=None):
        if self.cfg.representation=='frozen_identity':
            z=d['clean_identity'][rows];zero=z.new_zeros(len(rows));return z,zero,zero
        if not self.layers and self.selector is None:
            h=self.encoder([b[rows] for b in d['blocks']]);z=self.identity(h)
            if self.identity_gain is not None:z=d['clean_identity'][rows]+self.identity_gain*z
            zero=z.new_zeros(len(rows));return z,zero,zero
        h=self.encoder(d['blocks'])
        logp=h.new_zeros(len(rows));entropy=logp.clone()
        if self.selector is None:
            operators=[d['operators'][i] for i in self.relation_indices]
            for layer in self.layers:h=layer(h,operators)
            z=self.identity(h[rows])
            if self.identity_gain is not None:z=d['clean_identity'][rows]+self.identity_gain*z
            return z,logp,entropy
        query_indices=d['query_lookup'][rows]
        if torch.any(query_indices<0):raise ValueError('missing candidate context')
        candidates=d['candidate_nodes'][query_indices]
        valid=d['candidate_valid'][query_indices]
        local=h[candidates]
        selector_mode=mode or ('rl' if self.training and self.cfg.selector=='rl' else
                              'gumbel' if self.training else 'greedy')
        if self.cfg.selector=='random':selector_mode='random'
        self.selector.random_rank=((candidates*1103515245+candidates[:,0:1]*12345+1337)%2147483647).float()
        gate,logp,entropy=self.selector(local,valid,selector_mode)
        operators=[d['induced'][i][query_indices] for i in self.relation_indices]
        local=local*gate.unsqueeze(-1)
        for layer in self.layers:local=layer(local,operators,gate)
        pooled=(local*gate.unsqueeze(-1)).sum(1)/gate.sum(1,keepdim=True).clamp_min(1.)
        z=self.identity(.5*(local[:,0]+pooled))
        return z,logp,entropy

    def forward(self,d:dict[str,Any],rows:torch.Tensor,control:torch.Tensor,
                bank_rows:torch.Tensor|None=None,bank_values:torch.Tensor|None=None,
                bank_response:torch.Tensor|None=None,exclude_self:bool=True,
                selector_mode:str|None=None):
        if self.clip is not None and self.selector is None:
            if bank_rows is None:raise ValueError('Missing FIT bank')
            allz,_,_=self.encode(d,torch.cat((rows,bank_rows)),selector_mode)
            z=allz[:len(rows)];donor_z=allz[len(rows):]
            logp=z.new_zeros(len(rows));entropy=logp.clone()
        else:
            z,logp,entropy=self.encode(d,rows,selector_mode);donor_z=None
        conditioned=self.condition(torch.cat((z,control),dim=1)) if self.condition is not None else z
        outputs={};aux={'identity':z,'log_probability':logp,'selector_entropy':entropy}
        if self.clip is not None:
            if bank_rows is None or bank_values is None or bank_response is None:
                raise ValueError('retrieval head requires explicitly supplied FIT support')
            if donor_z is None:donor_z,_,_=self.encode(d,bank_rows,'greedy' if self.selector else None)
            q=F.normalize(self.clip(torch.cat((torch.zeros_like(z),torch.zeros_like(z),z),1)),dim=-1)
            k=F.normalize(self.clip(torch.cat((torch.zeros_like(donor_z),bank_response,donor_z),1)),dim=-1)
            logits=q@k.T/self.log_temperature.exp().clamp(.02,.3)
            if exclude_self:logits=logits.masked_fill(rows[:,None]==bank_rows[None,:],-1e9)
            w=torch.softmax(logits,dim=-1)
            outputs['retrieval']=w@bank_values
            aux['weights']=w
        if self.empirical is not None:
            outputs['empirical']=d['mean']+d['output_scale']*self.empirical(conditioned)
        if self.reg is not None:
            response,activities=self.reg(conditioned,d['root_regulator'][rows],d.get('regulator_graph'))
            outputs['signed']=d['mean']+d['output_scale']*response
            aux['activities']=activities;aux['sign_penalty']=self.reg.sign_penalty()
        if self.cfg.head=='mixture':
            pi=torch.softmax(self.expert_gate(conditioned),dim=-1)
            prediction=sum(pi[:,i:i+1]*outputs[name] for i,name in enumerate(('retrieval','signed','empirical')))
            aux['expert_weights']=pi
        else:prediction=outputs[self.cfg.head]
        aux['experts']=outputs
        return prediction,aux


def row_correlation(a:torch.Tensor,b:torch.Tensor)->torch.Tensor:
    a=a-a.mean(-1,keepdim=True);b=b-b.mean(-1,keepdim=True)
    return (a*b).sum(-1)/(a.square().sum(-1).sqrt()*b.square().sum(-1).sqrt()).clamp_min(1e-12)


def response_loss(pred,target,scale,mse_weight=.25):
    mse=((pred-target)/scale).square().mean(-1)
    return mse_weight*mse+1-row_correlation(pred,target)
