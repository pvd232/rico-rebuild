"""Optional twelve-step activity dynamics; no terminal expression channels."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class PropagatedActivities(nn.Module):
    def __init__(self, graph, device='cuda'):
        super().__init__();self.depth=12;self.enabled=True;self.shuffled=False;self.execution="vectorized"
        self.names=tuple(map(str,graph['relation_names']))
        self.n_states=len(graph['state_ids']);self.n_queries=len(graph['hgnc_ids']);self.n_genes=len(graph['output_genes'])
        device=torch.device(device)
        def buf(name,value,dtype=None):self.register_buffer(name,torch.as_tensor(value,device=device,dtype=dtype),persistent=False)
        def matrix(name,index,value,shape):
            m=torch.sparse_coo_tensor(torch.as_tensor(index,device=device),torch.as_tensor(value,device=device),shape).coalesce().to_sparse_csr()
            self.register_buffer(name,m,persistent=False)
        buf('query_nodes',graph['query_gene_nodes']);buf('stress_nodes',graph['stress_nodes']);buf('stress_required',graph['stress_required_gene'])
        buf('process_group',graph['process_group'])
        buf('is_process',np.isin(graph['state_ids'],graph.get('process_ids',[])) | (graph['process_group']>=0))
        self.process_source_logits=nn.Parameter(torch.full((int(graph['process_group'].max())+1,),math.atanh(.5),device=device))
        for role in range(7):
            keep=graph['seed_role']==role
            matrix(f'seed_{role}',np.stack((graph['seed_node'][keep],graph['seed_query'][keep])),graph['seed_value'][keep],(self.n_states,self.n_queries))
        # One-time ragged-to-padded compilation; each forward gathers only the
        # requested intervention rows instead of seven sparse one-hot products.
        counts=np.bincount(graph['seed_query'],minlength=self.n_queries)
        width=max(1,int(counts.max()))
        node=np.zeros((self.n_queries,width),np.int64)
        role=np.zeros_like(node);value=np.zeros(node.shape,np.float32)
        cursor=np.zeros(self.n_queries,np.int64)
        for q,n,r,v in zip(graph['seed_query'],graph['seed_node'],graph['seed_role'],graph['seed_value']):
            k=cursor[q];node[q,k]=n;role[q,k]=r;value[q,k]=v;cursor[q]+=1
        buf('seed_node_table',node);buf('seed_role_table',role);buf('seed_value_table',value)
        mass=np.ones(self.n_states,np.float32)
        for i,name in enumerate(self.names):
            if name=='complex_required_component':continue
            ix=graph[f'edge_{i}_index'];np.add.at(mass,ix[1],np.abs(graph[f'edge_{i}_weight']))
        kinds=[];sources=[];targets=[];roles=[];weights=[];unknown=[]
        for i,name in enumerate(self.names):
            ix=graph[f'edge_{i}_index'];value=graph[f'edge_{i}_weight']
            if name=='complex_required_component':buf('component_source',ix[0]);buf('component_target',ix[1]);kinds.append(0);continue
            normalized=value/mass[ix[1]]
            matrix(f'adjacency_{i}',ix[::-1].copy(),normalized,(self.n_states,self.n_states))
            sources.append(ix[0]);targets.append(ix[1]);weights.append(normalized)
            roles.append(np.full(len(value),i,np.int64));unknown.append(np.full(len(value),'unknown' in name,bool))
            kinds.append(-1 if 'negative' in name or name=='product_to_inhibitor' else (0 if 'unknown' in name else 1))
        for name,parts in (('edge_source',sources),('edge_target',targets),('edge_role',roles),('edge_weight',weights),('edge_unknown',unknown)):
            buf(name,np.concatenate(parts))
        buf('relation_sign',kinds,torch.float32)
        initial=torch.zeros(len(self.names),device=device)
        for i,name in enumerate(self.names):
            if kinds[i]==0:initial[i]=math.atanh(-.2 if 'engagement' in name else .2)
        self.relation_logits=nn.Parameter(initial)
        self.seed_logits=nn.Parameter(torch.zeros(7,device=device));self.seed_logits.data[3:]=math.atanh(-.1)
        self.propagation_logit=nn.Parameter(torch.zeros((),device=device))
    def source_gains(self):
        learned=self.process_source_logits.tanh()
        # Unseen processes share the FIT-supported mean, avoiding an arbitrary
        # twofold initialization jump from supported (.5) to unsupported (1).
        fallback=torch.where(self.is_process,learned.mean(),torch.ones_like(self.process_group,dtype=learned.dtype))
        return torch.where(self.process_group>=0,learned.index_select(0,self.process_group.clamp_min(0)),fallback)

    def coefficients(self):
        return torch.where(self.relation_sign!=0,.5*self.relation_sign*self.relation_logits.sigmoid(),.5*self.relation_logits.tanh())

    def process_seed(self,queries,node_table=None):
        """Canonical typed membership seed, optionally with controlled assignments."""
        effects=torch.cat((-self.seed_logits[:2].sigmoid(),self.seed_logits[2:3].sigmoid(),self.seed_logits[3:].tanh()))
        values=self.seed_value_table[queries]*effects[self.seed_role_table[queries]]
        nodes=self.seed_node_table if node_table is None else node_table
        return values.new_zeros((len(queries),self.n_states)).scatter_add(1,nodes[queries],values)

    def seed(self,queries):
        if self.execution=='fused':
            seed=self.process_seed(queries)
            return seed.scatter_add(1,self.query_nodes[queries,None],-torch.ones((len(queries),1),device=queries.device))
        onehot=torch.zeros((self.n_queries,len(queries)),device=queries.device)
        onehot[queries,torch.arange(len(queries),device=queries.device)]=1.
        effects=torch.cat((-self.seed_logits[:2].sigmoid(),self.seed_logits[2:3].sigmoid(),self.seed_logits[3:].tanh()))
        value=onehot.new_zeros((self.n_states,len(queries)))
        for r in range(7):value=value+effects[r]*torch.sparse.mm(getattr(self,f'seed_{r}'),onehot)
        value=value.T;value=value.scatter_add(1,self.query_nodes[queries,None],-torch.ones((len(queries),1),device=queries.device))
        return value

    def states(self,queries,*,disabled_relations=(),depth=None,seed=None,observer=None):
        seed=self.seed(queries) if seed is None else seed
        state=seed.tanh();coeff=self.coefficients();rho=.8*self.propagation_logit.sigmoid()
        availability=(self.query_nodes[queries,None]!=self.stress_required[None]).to(seed.dtype)
        source_gain=self.source_gains()
        if disabled_relations:
            coeff=coeff*coeff.new_tensor([name not in disabled_relations for name in self.names])
        edge_gain=coeff.index_select(0,self.edge_role)*self.edge_weight*torch.where(self.edge_unknown,source_gain.index_select(0,self.edge_source),1.)
        if observer is not None:observer(0,state)
        for step in range(self.depth if depth is None else depth):
            incoming=torch.zeros_like(state)
            if self.execution=='reference':
                for i,name in enumerate(self.names):
                    if name=='complex_required_component':continue
                    value=state*source_gain if 'unknown' in name else state
                    incoming=incoming+coeff[i]*torch.sparse.mm(getattr(self,f'adjacency_{i}'),value.T).T
            else:
                # One batched gather/scatter across all typed edges. Avoid one
                # full state-sized dense intermediate for each sparse relation.
                incoming=incoming.index_add(1,self.edge_target,state.index_select(1,self.edge_source)*edge_gain)
            if 'complex_required_component' in self.names and 'complex_required_component' not in disabled_relations:
                component=state.new_zeros(state.shape).scatter_reduce(1,self.component_target[None].expand(len(queries),-1),state.index_select(1,self.component_source),reduce='amin',include_self=True)
                incoming=incoming+.5*component
            state=(seed+rho*incoming).tanh()
            # A required protein's direct knockdown prevents activation of its
            # curated stress-state instance. Negative generic activity persists.
            state=state.index_copy(1,self.stress_nodes,state.index_select(1,self.stress_nodes)*availability)
            if observer is not None:observer(step+1,state)
        return state

