"""AG context can modulate gene states without injecting an assay value vector."""
import torch
from torch import nn
from torch.nn import functional as F


def configure_ag_route(core, mode='legacy', cap=.1):
    if mode not in ('legacy','dilution_only','content_only','context_modulation'):
        raise ValueError(mode)
    if not 0 < cap < 1:
        raise ValueError('Context modulation cap must lie between zero and one')
    for layer in core.layers:
        layer.ag_route=mode;layer.context_cap=cap
        if mode=='context_modulation' and not hasattr(layer,'context_weight'):
            # Zero starts at an identity multiplier and still has a nonzero
            # derivative. Construction consumes no RNG and uses no outcomes.
            layer.register_parameter('context_weight',nn.Parameter(layer.gate.new_zeros((64,64))))
        layer.regulatory_share_logit.requires_grad_(mode!='context_modulation')


def apply_gene_route(layer,target,message,present,established,regulatory,share,legacy,gene_target):
    mode=getattr(layer,'ag_route','legacy')
    if mode=='explicit_context':
        from .shared_program.context import gene_context
        return gene_context(layer,target,message,present,established,regulatory,legacy,gene_target)
    if mode=='legacy':return legacy
    existing=(established[...,None]*message[:,:8]).sum(1)
    context=(regulatory[...,None]*message[:,8:]).sum(1)
    own=layer.self_projection(target)
    blend=layer.mix_logit.sigmoid()*present[:,:8].any(1,keepdim=True)
    base=(1-blend)*own+blend*existing
    if mode=='context_modulation':
        # Region evidence supplies bounded confidence in each existing state
        # coordinate. Zero base stays zero at every evidence magnitude. The
        # directed activity model supplies new process-to-expression effects.
        direction=F.normalize(context,p=2,dim=1,eps=1e-8)
        modulation=layer.context_cap*F.linear(direction,layer.context_weight).tanh()
        modulation=modulation*present[:,8:].any(1,keepdim=True)
        output=base*(1+modulation)
    else:
        # Attribution only: separate forced reweighting from additive content.
        # These two diagnostic modes are not training architectures.
        all_blend=layer.mix_logit.sigmoid()*present.any(1,keepdim=True)
        if mode=='dilution_only':output=(1-all_blend)*own+all_blend*(1-share)*existing
        else:output=base+all_blend*share*context
    return torch.where(gene_target[:,None],output,legacy)

