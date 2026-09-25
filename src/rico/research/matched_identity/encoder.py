"""TxPert-inspired identities; the downstream Hopfield recipe is unchanged.
Known-node tables are transductive. Shortcut edges are computational, not biology.
"""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class Arm:
    name: str
    operator: str = 'none'
    depth: int = 0
    node_input: str = 'features'
    shortcuts: bool = False
    rewire: bool = False
    residual: bool = False
    def record(self): return asdict(self)

ARMS = [Arm('baseline',node_input='baseline'), Arm('fusion'),
    Arm('typed_mean_2','typed',2), Arm('gat_hybrid_4','hybrid',4),
    Arm('union_2','union',2), Arm('union_4','union',4),
    Arm('union_shortcuts_4','union',4,shortcuts=True),
    Arm('union_shortcuts_table_4','union',4,'table',True),
    Arm('union_shortcuts_features_table_4','union',4,'features_table',True),
    Arm('union_shortcuts_rewired_4','union',4,shortcuts=True,rewire=True),
    Arm('union_shortcuts_residual_4','union',4,shortcuts=True,residual=True)]

def segment_softmax(value,target,count):
    maximum=value.new_full((count,),-torch.inf)
    maximum.scatter_reduce_(0,target,value,reduce='amax',include_self=True)
    exp=(value-maximum[target]).exp()
    denominator=value.new_zeros(count).index_add(0,target,exp)
    return exp/denominator[target].clamp_min(1e-12)

class AttentionLayer(nn.Module):
    def __init__(self,edge_features=0,gat=False):
        super().__init__();self.gat=gat;self.heads=4;self.d=16
        self.q=nn.Linear(64,64,bias=False);self.k=nn.Linear(64,64,bias=False)
        self.v=nn.Linear(64,64,bias=False);self.out=nn.Linear(64,64,bias=False)
        self.edge_k=nn.Linear(edge_features,64,bias=False) if edge_features else None
        self.edge_b=nn.Linear(edge_features,4,bias=False) if edge_features else None
        self.a=nn.Parameter(torch.ones(4,16)/4) if gat else None
        self.n1=nn.LayerNorm(64);self.n2=nn.LayerNorm(64)
        self.ff=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))

    def forward(self,h,graph):
        dst,src,feature=graph;n=len(h)
        q=self.q(h).view(n,4,16);k=self.k(h).view(n,4,16)
        v=self.v(h).view(n,4,16);parts=[]
        ek=self.edge_k(feature).view(-1,4,16) if self.edge_k is not None else None
        eb=self.edge_b(feature) if self.edge_b is not None else None
        for head in range(4):
            if self.gat:
                score=(F.leaky_relu(q[dst,head]+k[src,head],.2)*self.a[head]).sum(-1)
            else:
                interaction=q[dst,head]*k[src,head]
                score=(interaction if ek is None else interaction*ek[:,head]).sum(-1)/4
                if eb is not None:score=score+eb[:,head]
            probability=segment_softmax(score,dst,n)
            sparse=torch.sparse_coo_tensor(torch.stack((dst,src)),probability,(n,n)).coalesce()
            parts.append(torch.sparse.mm(sparse,v[:,head]))
        h=self.n1(h+self.out(torch.cat(parts,-1)))
        return self.n2(h+self.ff(h))

class TypedMean(nn.Module):
    def __init__(self,count):
        super().__init__();self.maps=nn.ModuleList([nn.Linear(64,64,bias=False) for _ in range(count)])
        self.gate=nn.Linear(64,count);self.norm=nn.LayerNorm(64)
    def forward(self,h,graphs):
        gate=self.gate(h).softmax(-1);result=h
        for i,(dst,src,_) in enumerate(graphs):
            degree=torch.bincount(dst,minlength=len(h)).clamp_min(1).to(h.dtype)
            op=torch.sparse_coo_tensor(torch.stack((dst,src)),1/degree[dst],(len(h),len(h))).coalesce()
            result=result+gate[:,i:i+1]*self.maps[i](torch.sparse.mm(op,h))
        return self.norm(F.gelu(result))

class IdentityEncoder(nn.Module):
    def __init__(self,arm,widths,nodes,relations,edge_features):
        super().__init__();self.arm=arm
        if arm.node_input=='baseline':return
        self.table=nn.Parameter(torch.empty(nodes,64)) if arm.node_input in ('table','features_table') else None
        if self.table is not None:nn.init.kaiming_uniform_(self.table,a=math.sqrt(5))
        self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(w,32),nn.LayerNorm(32),nn.GELU(),nn.Linear(32,32)) for w in widths]) if arm.node_input!='table' else None
        self.fuse=nn.Sequential(nn.Linear(32*len(widths),64),nn.LayerNorm(64),nn.GELU()) if self.blocks is not None else None
        if arm.operator=='typed':self.layers=nn.ModuleList([TypedMean(relations) for _ in range(arm.depth)])
        elif arm.operator=='hybrid':
            self.channels=nn.ModuleList([nn.ModuleList([AttentionLayer(gat=True) for _ in range(arm.depth)]) for _ in range(relations)])
            self.channel_gate=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
            self.channel_map=nn.Linear(64,64,bias=False)
        elif arm.operator=='union':self.layers=nn.ModuleList([AttentionLayer(edge_features=edge_features) for _ in range(arm.depth)])
        self.project=nn.Linear(64,64)
        self.gain=nn.Parameter(torch.tensor(.1)) if arm.residual else None

    def forward(self,p):
        if self.arm.node_input=='baseline':return p['clean_identity']
        h=self.table
        if self.blocks is not None:
            encoded=self.fuse(torch.cat([f(x) for f,x in zip(self.blocks,p['blocks'])],-1))
            h=encoded if h is None else encoded+h
        if self.arm.operator=='typed':
            for layer in self.layers:h=layer(h,p['relation_graphs'])
        elif self.arm.operator=='hybrid':
            original=h;channels=[]
            for layers,graph in zip(self.channels,p['relation_graphs']):
                current=original
                for layer in layers:current=layer(current,graph)
                channels.append(current)
            stack=torch.stack(channels,1)
            weights=self.channel_gate(torch.cat((original[:,None].expand_as(stack),stack),-1)).softmax(1)
            h=(weights*self.channel_map(stack)).sum(1)
        elif self.arm.operator=='union':
            key='rewired' if self.arm.rewire else 'union_shortcuts' if self.arm.shortcuts else 'union'
            for layer in self.layers:h=layer(h,p[key])
        z=self.project(h)
        # FIT-only coordinate normalization; no TUNE/HOLD moments are fitted.
        fit=z[p['rows']['fit']];mu=fit.mean(0,keepdim=True)
        sd=fit.std(0,correction=0,keepdim=True).clamp_min(1e-3)
        z=1.4*(z-mu)/sd
        return z if self.gain is None else p['clean_identity']+self.gain*z
