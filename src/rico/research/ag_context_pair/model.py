"""One identity and one Hopfield predictor, initialized to the approved model.

The graph residual is upstream of retrieval, not a mixture of predictions.
Only FIT targets train it. Computational shortcut edges retain separate provenance.
"""
from dataclasses import dataclass, asdict
import torch
from torch import nn
from rico.domain.hopfield.model import HopfieldEncoder
from rico.domain.asymmetric_hopfield import views
from rico.domain.asymmetric_calibrated import calibrated_weights
from .attention import OrderedAttention as AttentionLayer

@dataclass(frozen=True)
class Config:
    name: str
    depth: int = 0
    shortcuts: bool = False
    seed_identity: bool = True
    alphagenome: str = 'off'
    context_scope: str = 'targets'
    rewired: bool = False
    hop_lr: float = 0.
    identity_lr: float = .0002
    penalty: float = .1
    updates: int = 120
    def record(self): return asdict(self)

CONFIGS = [Config('incumbent', updates=0)]
for operator, depth in (('mlp', 0), ('union4', 4)):
    CONFIGS.append(Config(operator + '_ag_off', depth=depth, shortcuts=True))
    for modality in ('tf', 'multimodal'):
        for scope in ('targets', 'full'):
            CONFIGS.append(Config(f'{operator}_{modality}_{scope}', depth=depth,
                                 shortcuts=True, alphagenome=modality,
                                 context_scope=scope))

class Model(nn.Module):
    def __init__(self,cfg,p,saved):
        super().__init__(); self.cfg=cfg
        self.hop=HopfieldEncoder(192,384,128)
        self.hop.load_state_dict(saved['state_dict'])
        self.initial_policy=saved['policy'].copy()
        self.active=cfg.identity_lr>0 and cfg.updates>0
        if cfg.hop_lr==0: self.hop.requires_grad_(False)
        if not self.active: return
        self.blocks=nn.ModuleList([
            nn.Sequential(nn.Linear(x.shape[1],32),nn.LayerNorm(32),nn.GELU(),nn.Linear(32,32))
            for x in p['blocks']])
        self.fuse=nn.Sequential(nn.Linear(32*len(self.blocks),64),nn.LayerNorm(64),nn.GELU())
        self.layers=nn.ModuleList([AttentionLayer(edge_features=p['union'][2].shape[1]) for _ in range(cfg.depth)])
        self.readout=nn.Linear(64,64)
        nn.init.zeros_(self.readout.weight); nn.init.zeros_(self.readout.bias)

    def _identity(self,p):
        base=p['clean_identity']
        if not self.active:return base,base.new_zeros(base.shape)
        h=self.fuse(torch.cat([f(x) for f,x in zip(self.blocks,p['blocks'])],-1))
        if self.cfg.seed_identity:h=h+base
        graph=p['rewired'] if self.cfg.rewired else p['union_shortcuts'] if self.cfg.shortcuts else p['union']
        for layer in self.layers:h=layer(h,graph)
        # Zero initialization makes step 0 exactly the original function. This
        # does not normalize a nearly-zero output by its nearly-zero variance.
        delta=self.readout(h)
        return base+delta,delta

    def identity(self,p):
        # The original Hopfield retains its original numeric profile. Only the
        # new identity computation uses full FP32 GEMMs and ordered reductions.
        precision=torch.get_float32_matmul_precision()
        tf32=torch.backends.cuda.matmul.allow_tf32
        try:
            torch.set_float32_matmul_precision('highest')
            torch.backends.cuda.matmul.allow_tf32=False
            return self._identity(p)
        finally:
            torch.set_float32_matmul_precision(precision)
            torch.backends.cuda.matmul.allow_tf32=tf32

    def similarity(self,p,split):
        z,delta=self.identity(p)
        keys=self.hop(views(z[p['rows']['fit']],p['fit_response']))
        queries=self.hop(views(z[p['rows'][split]]))
        return queries@keys.T,delta

    def predict(self,p,split,policy):
        similarity,_=self.similarity(p,split)
        return calibrated_weights(similarity,policy)@p['fit_values']+p[split+'_shift']
