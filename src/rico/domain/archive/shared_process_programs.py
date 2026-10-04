"""FIT-learned shared programs in the existing common expression decoder.

Known terminal routes remain intact. Only the added field can learn expression
effects without a curated terminal edge. No baseline-error target is used.
"""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rico.domain.archive.shared_mechanism_decoder import SignedActivitySharedDecoder, CalibratedSharedMechanismDecoder


class ProcessPrograms(nn.Module):
    def __init__(self, base, graph, rank, node_table=None):
        super().__init__()
        self.base=base;self.enabled=True;self.program_enabled=True;self.shuffled=False
        # Execution is explicit; batching is promoted only after measured parity
        # and throughput. These diagnostic controls do not change checkpoint keys.
        self.execution='separate';self.program_depth=None;self.output_mask=None
        self.router=None
        self.connected_readout=None
        self.outputs=(*base.outputs,'learned_process_program')
        self.n_genes=base.n_genes
        nodes=np.flatnonzero(np.isin(graph['state_ids'],graph.get('process_ids',[])) | (graph['process_group']>=0))
        if not len(nodes):raise ValueError('No process states')
        # Keep the existing FIT-indistinguishable groups. Unsupported processes
        # share one fallback, rather than receiving arbitrary untrained programs.
        groups=graph['process_group'][nodes].copy()
        groups[groups<0]=int(graph['process_group'].max())+1
        unique,inverse=np.unique(groups,return_inverse=True)
        device=base.calibration.device
        self.register_buffer('process_nodes',torch.as_tensor(nodes,device=device))
        self.register_buffer('pool_index',torch.as_tensor(inverse,device=device))
        self.register_buffer('pool_count',torch.as_tensor(np.bincount(inverse),device=device,dtype=torch.float32))
        self.register_buffer('program_seed_nodes',base.seed_node_table.clone() if node_table is None else node_table.clone())
        self.register_buffer('field_scale',torch.ones((),device=device))
        self.U=nn.Parameter(torch.zeros(len(unique),rank,device=device))
        self.V=nn.Parameter(torch.zeros(base.n_genes,rank,device=device))

    def activities(self,queries):
        b=self.base
        seed=b.process_seed(queries,self.program_seed_nodes)
        state=(b.states(queries,seed=seed,depth=self.program_depth) if self.router is None
               else self.router.states(b,queries,seed,depth=self.program_depth))
        return self.pool_states(state)

    def pool_states(self,state):
        state=state.index_select(1,self.process_nodes)
        pooled=state.new_zeros((len(state),len(self.pool_count))).index_add(1,self.pool_index,state)/self.pool_count
        return F.normalize(pooled,dim=1,eps=1e-8)

    def field(self,queries):
        return self.field_from_activities(self.activities(queries))

    def field_from_activities(self,activity):
        raw=(activity@self.U)@self.V.T
        rms=raw.square().mean(1,keepdim=True).clamp_min(1e-20).sqrt()
        return raw/torch.maximum(rms,self.field_scale)

    def forward(self,queries):
        if not self.enabled:return self.field_scale.new_zeros((len(queries),self.n_genes,len(self.outputs)))
        b=self.base
        if self.execution=='batched' and self.router is None and b.enabled and self.program_enabled and self.program_depth in (None,b.depth):
            # Distinct seed configurations share parameters, not states. Stack
            # the independent query batches; nonlinear propagation is unchanged.
            seed=torch.cat((b.seed(queries),b.process_seed(queries,self.program_seed_nodes)))
            state=b.states(torch.cat((queries,queries)),seed=seed)
            old=b.bound_outputs(b.outputs_from_states(state[:len(queries)]))
            if b.shuffled:old=old[:,b.null_output_permutation]
            field=self.field_from_activities(self.pool_states(state[len(queries):]))
        else:
            old=b(queries)
            field=self.field(queries) if self.program_enabled else old.new_zeros(old.shape[:2])
        value=torch.cat((old,field[...,None]),-1)
        if self.connected_readout is not None:
            seed=b.process_seed(queries,self.program_seed_nodes)
            extra=self.connected_readout(b,queries,seed,self.V)
            value=torch.cat((value,extra[...,None]),-1)
        return value if self.output_mask is None else value*self.output_mask

    @torch.no_grad()
    def constrain(self):
        for w in (self.U,self.V):
            norm=torch.linalg.eigvalsh(w.T@w)[-1].clamp_min(0).sqrt()
            w.div_((norm/1.5).clamp_min(1.))
        if self.connected_readout is not None:self.connected_readout.constrain()


class ProgramSharedDecoder(SignedActivitySharedDecoder):
    """Preserve the old signed-gain budget; one separate bounded program field.

Both still enter the same mixed hidden units. The added field has RMS <=1 and
its own <=25%-of-FIT-reference prediction bound, including interactions.
"""
    def budget(self,gain):
        return torch.cat((gain[:-1]/gain[:-1].abs().sum().clamp_min(1.),gain[-1:].clamp(-1.,1.)))

    def effective_weight(self):
        n=self.basis.shape[1]
        direction=F.normalize(self.input.weight[:,n:],dim=0,eps=1e-12)
        return torch.cat((self.input.weight[:,:n],direction*(self.budget(self.activity_gain)*self.activity_cap)[None]),1)

    @torch.no_grad()
    def constrain(self):
        self.activity_gain.copy_(self.budget(self.activity_gain))
        n=self.basis.shape[1];sign=torch.where(self.activity_gain<0,-1.,1.)
        old=F.normalize(self.input.weight[:,n:],dim=0,eps=1e-12)
        self.input.weight.copy_(self.effective_weight())
        CalibratedSharedMechanismDecoder.constrain(self)
        column=self.input.weight[:,n:].clone();norm=column.norm(dim=0)
        self.activity_gain.copy_(self.budget(sign*norm/self.activity_cap))
        direction=sign[None]*F.normalize(column,dim=0,eps=1e-12)
        self.input.weight[:,n:].copy_(torch.where((norm>1e-12)[None],direction,old))

    @classmethod
    @torch.no_grad()
    def expand(cls,old):
        new=cls(old.basis,len(old.activity_gain)+1,old.width)
        state=old.state_dict();newstate=new.state_dict()
        for name,value in state.items():
            if name=='input.weight':newstate[name][:,:-1].copy_(value)
            elif name in ('activity_gain','activity_cap'):newstate[name][:-1].copy_(value)
            else:newstate[name].copy_(value)
        new.load_state_dict(newstate)
        wp,wm=old.output.weight.chunk(2,-1)
        new.input.weight[:,-1].copy_(F.normalize((wp-wm).flatten(),dim=0))
        new.activity_gain[-1]=0.
        new.activity_cap[-1]=.25*new.response_rms/(2.4*new.output_scale*new.activity_scale)
        new.execution='contracted'
        return new


def replace_optimizer_parameter(optimizer,old,new):
    """Retain Adam history; zero-pad moments for the single new input column."""
    for group in optimizer.param_groups:
        group['params']=[new if p is old else p for p in group['params']]
    state=optimizer.state.pop(old,{})
    padded={}
    for name,value in state.items():
        if torch.is_tensor(value) and value.shape==old.shape and old.shape!=new.shape:
            v=torch.zeros_like(new);v[tuple(slice(0,s) for s in old.shape)]=value;padded[name]=v
        else:padded[name]=value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
    optimizer.state[new]=padded
