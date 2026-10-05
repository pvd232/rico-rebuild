"""Optimizer parameter groups and model constraints."""
import torch
from rico.domain.mil.spectral_constraints import evidence_maps, project_spectral_ball_


def optimizers(model):
    context = [p for n,p in model.named_parameters() if n.endswith(('.context_weight','.context_shift'))]
    context_ids = {id(p) for p in context}
    backbone = list(model.core.student.parameters())+model.core.graph_parameters()
    groups = [dict(params=[p for p in backbone if p.requires_grad and id(p) not in context_ids],
                   lr=.001,weight_decay=.0001,multiplier=1.,role='backbone'),
              dict(params=[model.matrix],lr=.0003,weight_decay=0.,multiplier=.3,role='backbone'),
              dict(params=[model.log_temperature],lr=.0001,weight_decay=0.,multiplier=.1,role='backbone'),
              dict(params=list(model.activity.parameters())+[p for n,p in model.shared_decoder.named_parameters()
                   if n not in ('activity_gain','basis')],lr=.001,weight_decay=0.,multiplier=1.,role='mechanism'),
              dict(params=context,lr=.001,weight_decay=0.,multiplier=1.,role='context')]
    if hasattr(model,'log_family_interaction_ratio'):
        groups.append(dict(params=[model.log_family_interaction_ratio],lr=.03,weight_decay=0.,multiplier=30.,role='backbone'))
    if hasattr(model,'biological'):
        groups.append(dict(params=list(model.biological.parameters()),lr=.001,weight_decay=.0001,multiplier=1.,role='biology'))
    optimizer = torch.optim.AdamW(groups,fused=True)
    gain_optimizer = torch.optim.Adam([model.shared_decoder.activity_gain],lr=.05)
    actual = [id(p) for opt in (optimizer,gain_optimizer) for group in opt.param_groups for p in group['params']]
    if len(actual) != len(set(actual)) or set(actual) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError('Optimizer coverage differs from trainable model parameters')
    return optimizer, gain_optimizer



def constrain(model):
    model.core.constrain()
    project_spectral_ball_(evidence_maps(model.core),1.)
    model.shared_decoder.constrain()
    model.activity.constrain()
