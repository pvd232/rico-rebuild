"""Joint relation-aware response graph; exact query-specific two-hop computation.

No legacy graph output is added. Inputs and donor exclusion reproduce the saved
response64 / GenePT64 / Family64-KNN16 contract. Relation operators share the
node states at each layer. Fixed FIT response values remain inference assets.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

RELATIONS = ('interaction', 'activation_up', 'activation_down', 'repression_up',
             'repression_down', 'unsigned_up', 'unsigned_down', 'depmap')


def named_seed(seed, name):
    return (seed + int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little')) % (2**31)


class JointEpisodes:
    """Compile exact two-hop computation trees, sharing nodes within each query.

    Responses are query-specific even in ordinary FIT leave-one-out evaluation:
    the root response is removed from EVERY node's fallback and observation.
    Repeated nodes share one initial value; no degree truncation is performed.
    """
    def __init__(self, base, assets, interaction):
        self.base, self.assets = base, assets
        self.n, self.row, self.values = base.n, base.row, base.values
        self.similarity, self.roots = base.similarity, assets['roots']
        self.text = assets['text']
        self.ordinary_top = self.similarity.topk(17, dim=-1)
        n = len(self.row)
        old_nodes = assets['neighbors'].cpu().numpy()
        old_w = assets['weights'].cpu().numpy()
        old_ag = assets['ag_pair'].cpu().numpy()
        nbr = interaction['neighbors'].cpu().numpy()
        iw = interaction['weights'].cpu().numpy()
        self.adjacency = []
        for node in range(n):
            relations = []
            valid = iw[node] > 0
            relations.append((nbr[node, valid], iw[node, valid], np.full(valid.sum(), -1, np.int64)))
            for r in range(7):
                keep = old_w[node, r] > 0
                relations.append((old_nodes[node, keep], old_w[node, r, keep], old_ag[node, r, keep]))
            self.adjacency.append(relations)
        self.plans = [self._plan(root) for root in range(n)]
        self.cache = {}

    def _plan(self, root):
        first = sorted({root}.union(*(set(e[0].tolist()) for e in self.adjacency[root])))
        leaves = sorted(set(first).union(*(set(e[0].tolist()) for v in first for e in self.adjacency[v])))
        leaf_lookup = {v:i for i,v in enumerate(leaves)}
        first_lookup = {v:i for i,v in enumerate(first)}
        edge1, edge2 = [], []
        for r in range(8):
            es, ed, ew, ea = [], [], [], []
            for dst, node in enumerate(first):
                src, weight, pair = self.adjacency[node][r]
                es.extend(leaf_lookup[int(v)] for v in src)
                ed.extend([dst]*len(src)); ew.extend(weight); ea.extend(pair)
            edge1.append((np.asarray(es,np.int64),np.asarray(ed,np.int64),
                          np.asarray(ew,np.float32),np.asarray(ea,np.int64)))
            src, weight, pair = self.adjacency[root][r]
            edge2.append((np.array([first_lookup[int(v)] for v in src],np.int64),
                          np.zeros(len(src),np.int64),weight.astype(np.float32),pair.astype(np.int64)))
        return dict(nodes=np.array(leaves,np.int64), first=np.array([leaf_lookup[v] for v in first],np.int64),
                    root=first_lookup[root], edges=(edge1,edge2))

    def hide(self, idx, generator):
        return self.base.hide(idx, generator)

    def descriptor(self, roots, hidden=None, values=None):
        return dict(roots=roots, hidden=hidden, values=values)

    def build(self, idx, hidden=None, values=None):
        return self.descriptor(self.roots['fit'][idx],hidden,values)

    @torch.no_grad()
    def prepare(self, roots, hidden=None, values=None):
        key=tuple(roots.detach().cpu().tolist())
        if hidden is None and values is None and key in self.cache:
            return self.cache[key]
        device=roots.device; plans=[self.plans[v] for v in key]
        node_off=np.r_[0,np.cumsum([len(p['nodes']) for p in plans])]
        first_off=np.r_[0,np.cumsum([len(p['first']) for p in plans])]
        def tensor(parts): return torch.from_numpy(np.concatenate(parts)).to(device)
        nodes=tensor([p['nodes'] for p in plans])
        owner=tensor([np.full(len(p['nodes']),i,np.int64) for i,p in enumerate(plans)])
        first=tensor([p['first']+node_off[i] for i,p in enumerate(plans)])
        root_first=torch.tensor([p['root']+first_off[i] for i,p in enumerate(plans)],device=device)
        layers=[]
        for layer in (0,1):
            rels=[]
            for r in range(8):
                source_off=node_off if layer==0 else first_off
                dest_off=first_off if layer==0 else np.arange(len(plans))
                es=tensor([p['edges'][layer][r][0]+source_off[i] for i,p in enumerate(plans)])
                ed=tensor([p['edges'][layer][r][1]+dest_off[i] for i,p in enumerate(plans)])
                ew=tensor([p['edges'][layer][r][2] for p in plans])
                ea=tensor([p['edges'][layer][r][3] for p in plans])
                rels.append((es,ed,ew,ea))
            layers.append(rels)
        values=self.values if values is None else values
        top=self.ordinary_top if hidden is None else self.similarity.masked_fill(hidden[None],-torch.inf).topk(17,dim=-1)
        query_row=self.row[roots][owner]
        seed_parts=[]; obs_parts=[]; forbidden_max=0
        for start in range(0,len(nodes),4096):
            ns=nodes[start:start+4096]; qr=query_row[start:start+4096]
            candidates=top.indices[ns]; scores=top.values[ns]
            valid=(candidates!=qr[:,None]) | (qr[:,None]<0)
            position=torch.arange(17,device=device).expand_as(candidates)
            select=position.masked_fill(~valid,18).topk(16,largest=False,sorted=True).indices
            donors=candidates.gather(-1,select); logits=scores.gather(-1,select)
            assert torch.isfinite(logits).all()
            assert not ((donors==qr[:,None]) & (qr[:,None]>=0)).any()
            if hidden is not None: assert not hidden[donors].any()
            proxy=((logits/.18).softmax(-1)[...,None]*values[donors]).sum(1)
            row=self.row[ns]; observed=(row>=0)&(row!=qr)
            if hidden is not None: observed &= ~hidden[row.clamp_min(0)]
            seed_parts.append(torch.where(observed[:,None],values[row.clamp_min(0)],proxy))
            obs_parts.append(observed)
        observed=torch.cat(obs_parts)
        result=dict(seed=torch.cat(seed_parts),text=self.text[nodes]*(~observed)[:,None],observed=observed,
                    nodes=nodes,owner=owner,first=first,root_first=root_first,edges=layers)
        if hidden is None and values is self.values: self.cache[key]=result
        return result


def incoming_softmax(score, destination, count):
    index=destination[:,None].expand_as(score)
    maximum=score.new_full((count,score.shape[1]),-torch.inf)
    maximum.scatter_reduce_(0,index,score.detach(),reduce='amax',include_self=True)
    value=(score-maximum.index_select(0,destination)).exp()
    denominator=value.new_zeros(maximum.shape).index_add(0,destination,value)
    return value/denominator.index_select(0,destination).clamp_min(1e-30)


class RelationAttention(nn.Module):
    def __init__(self, seed, name):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed,name))
            self.value=nn.Linear(64,64,bias=False)
            self.source=nn.Linear(64,64,bias=False)
            self.target=nn.Linear(64,64,bias=False)
            self.attention=nn.Parameter(torch.randn(2,32)*(.01/math.sqrt(32)))
            nn.init.eye_(self.value.weight);nn.init.eye_(self.source.weight);nn.init.eye_(self.target.weight)

    def forward(self, source, target, edge, support, eta):
        src,dst,prior,pair=edge
        count=len(target)
        if not len(src):
            return target.new_zeros((count,64)),torch.zeros(count,dtype=torch.bool,device=target.device),None
        q=self.target(target).reshape(-1,2,32)
        k=self.source(source).reshape(-1,2,32)
        v=self.value(source).reshape(-1,2,32)
        score=(F.leaky_relu(k[src]+q[dst],.2)*self.attention).sum(-1)+prior.log()[:,None]
        alpha=incoming_softmax(score,dst,count)
        # Preserve AG's existing amplitude modulation, including singleton edges.
        # Normalizing this factor inside softmax would erase singleton evidence.
        multiplier=1+eta*support[pair.clamp_min(0)]*(pair>=0) if support is not None else torch.ones_like(prior)
        weighted=alpha*multiplier[:,None]
        edge_message=weighted[...,None]*v[src]
        result=v.new_zeros((count,2,32)).index_add(0,dst,edge_message).reshape(count,64)
        present=torch.zeros(count,dtype=torch.bool,device=target.device);present[dst]=True
        return result,present,dict(attention=alpha,multiplier=multiplier,logits=score,edge_message=edge_message)


class JointLayer(nn.Module):
    def __init__(self, seed, layer):
        super().__init__()
        self.messages=nn.ModuleDict({r:RelationAttention(seed,f'layer{layer}/{r}') for r in RELATIONS})
        with torch.random.fork_rng():
            torch.manual_seed(named_seed(seed,f'layer{layer}/combination'))
            self.self_projection=nn.Linear(64,64,bias=False);nn.init.eye_(self.self_projection.weight)
            self.gate=nn.Parameter(torch.randn(8,128)*(.001/math.sqrt(128)))
            self.mix_logit=nn.Parameter(torch.tensor(math.log(.38/.62)))

    def forward(self, source, target, edges, active, support, eta, capture=False):
        messages=[];present=[];attention={}
        for i,r in enumerate(RELATIONS):
            if active[i]:
                m,p,d=self.messages[r](source,target,edges[i],support,eta)
            else:m,p,d=torch.zeros_like(target),torch.zeros(len(target),device=target.device,dtype=torch.bool),None
            messages.append(m);present.append(p)
            if capture and d is not None:attention[r]=d
        message=torch.stack(messages,1);mask=torch.stack(present,1)
        score=(target[:,None,:]*self.gate[:,:64]).sum(-1)+(message*self.gate[:,64:]).sum(-1)
        score=score.masked_fill(~mask,-torch.inf)
        score=torch.where(mask.any(1,keepdim=True),score,torch.zeros_like(score))
        weight=score.softmax(1)*mask
        contribution=weight[...,None]*message
        blend=self.mix_logit.sigmoid()*mask.any(1,keepdim=True)
        output=(1-blend)*self.self_projection(target)+blend*contribution.sum(1)
        return output,dict(message=message,relation_weight=weight,contribution=contribution,output=output,attention=attention)


class JointResponseCore(nn.Module):
    def __init__(self, base, episode, seed, arm, chunk=32):
        super().__init__()
        self.student=base.student
        self.graph_input=base.graph_input
        self.text_projection=base.text_projection
        self.episode=episode;self.chunk=chunk
        self.active=[True]+[arm!='interaction']*7
        self.use_ag=arm=='hetero_ag'
        self.layers=nn.ModuleList([JointLayer(seed,k) for k in range(2)]).to(base.graph_input.weight.device)
        self.eta=nn.Parameter(base.graph_input.weight.new_zeros(()),requires_grad=self.use_ag)
        for layer in self.layers:
            for i,r in enumerate(RELATIONS): layer.messages[r].requires_grad_(self.active[i])
        self.capture_remaining=0;self.records=[]
        self.watch=[]

    def graph_parameters(self):
        return [self.graph_input.weight,self.text_projection.weight]+[p for p in self.layers.parameters() if p.requires_grad]

    def ag(self, capture):
        if not self.use_ag:return None,{}
        assets=self.episode.assets
        raw=assets['ag_promoter']
        if capture:raw=raw.detach().requires_grad_(True)
        logged=torch.log1p(raw)
        standardized=(logged-assets['ag_mean'])/assets['ag_std']
        protein=standardized@assets['ag_mapping']
        support=protein.sigmoid().flatten()
        return support,dict(ag_raw=raw,ag_log1p=logged,ag_standardized=standardized,ag_protein=protein,ag_support=support)

    def one(self, pack, capture=False):
        text=self.text_projection(pack['text']);initial=pack['seed']+text
        support,fields=self.ag(capture)
        first,d1=self.layers[0](initial,initial[pack['first']],pack['edges'][0],self.active,support,self.eta,capture)
        graph,d2=self.layers[1](first,first[pack['root_first']],pack['edges'][1],self.active,support,self.eta,capture)
        if capture:
            fields.update(seed=pack['seed'],GenePT_addition=text,initial=initial,graph=graph,
                          layer0_message=d1['message'],layer0_weights=d1['relation_weight'],layer0_contribution=d1['contribution'],
                          layer1_message=d2['message'],layer1_weights=d2['relation_weight'],layer1_contribution=d2['contribution'])
            for value in fields.values():
                if value.requires_grad:value.retain_grad()
            self.records.append(dict(fields=fields,attention=(d1['attention'],d2['attention'])))
        return graph

    def forward(self, identity, graph):
        results=[]
        for start in range(0,len(identity),self.chunk):
            pack=self.episode.prepare(graph['roots'][start:start+self.chunk],graph.get('hidden'),graph.get('values'))
            capture=self.capture_remaining>0
            if capture:self.capture_remaining-=1
            if torch.is_grad_enabled() and not capture:
                results.append(checkpoint(self.one,pack,False,use_reentrant=False,preserve_rng_state=False))
            else:results.append(self.one(pack,capture))
        graph_value=torch.cat(results)
        # Keep the original student matmul batch shape and normalization path.
        hidden=self.student.body[0](identity)+self.graph_input(graph_value)
        for layer in list(self.student.body)[1:]:hidden=layer(hidden)
        prototype=F.normalize(self.student.proto(hidden),dim=1)
        router=self.student.weight(hidden).softmax(1)
        return F.normalize(router*prototype,dim=1)

    @torch.no_grad()
    def constrain(self):self.eta.clamp_(min=0)

