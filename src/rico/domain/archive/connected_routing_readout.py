"""Bounded shared expression readout of optional-transmission activity changes.

The contrast is between two graph states, never between a prediction and a
response target. Its fixed FIT scales retain suppression by the explicit null.
"""
import torch
from torch import nn
from rico.domain.archive.selective_process_routing import SelectiveProcessRouter, segmented_probabilities
from rico.domain.archive.shared_process_programs import ProgramSharedDecoder


class CalibratedSelectiveRouter(SelectiveProcessRouter):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('inverse_temperature',self.calibration.new_ones(()))
        self.register_buffer('pool_reference',self.calibration.new_zeros(self.n_pools))

    def probabilities(self,seed):
        logits=self.inverse_temperature*(self.edge_logits(seed)-self.pool_reference[self.pool])
        null=(self.null_bias[self.pool_role]-.5).expand(len(seed),-1)
        all_p=segmented_probabilities(torch.cat((logits,null),1),self.segment_index,self.n_pools,self.mode)
        p,p0=all_p[:,:self.n_edges],all_p[:,self.n_edges:]
        if self.randomized:p=p[:,self.permutation]
        return p,p0


class ConnectedRoutingReadout(nn.Module):
    def __init__(self,router,rank):
        super().__init__();self.router=router;self.depth=12;self.enabled=True
        self.W=nn.Parameter(router.calibration.new_zeros((router.n_states,rank)))
        self.register_buffer('input_scale',router.calibration.new_ones(()))
        self.register_buffer('field_scale',router.calibration.new_ones(()))

    def contrast(self,base,queries,seed,route=None,depth=None):
        route=self.router.prepare(base,seed) if route is None else route
        depth=self.depth if depth is None else depth
        routed=self.router.states(base,queries,seed,route=route,depth=depth)
        null_route=dict(route,routed=torch.zeros_like(route['routed']))
        null=self.router.states(base,queries,seed,route=null_route,depth=depth)
        return routed-null

    def field_from_contrast(self,delta,V):
        raw=((delta/self.input_scale)@self.W)@V.T
        rms=raw.square().mean(1,keepdim=True).clamp_min(1e-20).sqrt()
        return raw/torch.maximum(rms,self.field_scale)

    def forward(self,base,queries,seed,V):
        if not self.enabled:return seed.new_zeros((len(queries),len(V)))
        return self.field_from_contrast(self.contrast(base,queries,seed),V)

    @torch.no_grad()
    def constrain(self):
        norm=torch.linalg.eigvalsh(self.W.T@self.W)[-1].clamp_min(0).sqrt()
        self.W.div_((norm/1.5).clamp_min(1.))


class ConnectedProgramDecoder(ProgramSharedDecoder):
    """One shared nonlinear decoder; terminal, process, routing budgets separate.

Each group has <=25% FIT-reference prediction influence. The original terminal
and program weights/gains are preserved exactly by zero-gain expansion.
"""
    def budget(self,gain):
        return torch.cat((gain[:-2]/gain[:-2].abs().sum().clamp_min(1.),gain[-2:].clamp(-1.,1.)))
