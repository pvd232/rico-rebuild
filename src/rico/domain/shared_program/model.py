"""Explicit construction and inference for the response-context/program model."""
from __future__ import annotations
import copy
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from rico.domain.direct_mil import DirectMILStudent
from rico.domain.balanced_identity_metric import BalancedIdentityMetricStudent
from rico.domain.resident_regulatory_graph import ResidentTypedRegulatoryCore
from rico.domain.ag_context_route import configure_ag_route
from rico.domain.mechanism_activity import MechanismActivity
from rico.domain.shared_mechanism_decoder import SignedActivitySharedDecoder
from rico.domain.shared_process_programs import ProgramSharedDecoder
from rico.domain.shared_response_basis import AdaptiveProgramDecoder, SharedBasisPrograms
from rico.domain.final_ablation_programs import spectral
from rico.domain.regulatory_gain_control import evidence_maps, project_spectral_ball_
from .serialization import seed_all, state_sha256

TEMPERATURE_MULTIPLIER = .975


def prepare(episodes, roots, hidden=None):
    return dict(roots=roots, hidden=hidden, pack_chunk=64,
                packs=[episodes.prepare(q, hidden) for q in roots.split(64)])


def program_predict(model, coefficients, rows, basis=None):
    basis = model.activity.gene_basis() if basis is None else basis
    if torch.is_grad_enabled():
        activity = torch.cat([checkpoint(model.activity.forward_with_basis, q, basis,
                                         use_reentrant=False) for q in rows.split(32)])
        return checkpoint(model.shared_decoder, coefficients, activity, use_reentrant=False)
    activity = torch.cat([model.activity.forward_with_basis(q, basis) for q in rows.split(128)])
    return model.shared_decoder(coefficients, activity)


@torch.no_grad()
def coefficient_query(model, env, rows):
    features = env.context['student_features']['fit']
    query = model.query(features[rows], prepare(env.episodes, env.episodes.roots['fit'][rows]))
    saved = model.log_temperature.clone()
    try:
        model.log_temperature.add_(math.log(TEMPERATURE_MULTIPLIER))
        return model.retrieve(query, features[rows], features, env.keys, env.context['memory'], rows)[0]
    finally:
        model.log_temperature.copy_(saved)


@torch.no_grad()
def calibrate_program(model, coefficients, rows, target=.05):
    head = model.shared_decoder
    activity = model.activity(rows)
    state = copy.deepcopy(head.state_dict())
    def trial(gain):
        head.load_state_dict(state)
        head.activity_gain[13] = gain
        head.constrain()
        return float((head(coefficients, activity)-head(coefficients, torch.zeros_like(activity))).square().mean().sqrt()/head.response_rms)
    lo, hi = 0., 1.
    for _ in range(20):
        mid = (lo+hi)/2
        if trial(mid) < target: lo = mid
        else: hi = mid
    achieved = trial((lo+hi)/2)
    if abs(achieved-target) >= 2e-5:
        raise ValueError('Program calibration could not reach the requested influence')
    return dict(target=target, achieved=achieved, gain=float(head.activity_gain[13]))


def construct_model(data, env, seed, program_rank=32):
    """Fresh initialization. All priors, metadata and teacher keys are arguments."""
    seed_all(seed+23)
    base = nn.Module()
    base.student = DirectMILStudent(176).cuda()
    with torch.no_grad():
        base.student.body[0].weight[:,64:].div_(data.interaction_scalar)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        base.graph_input = nn.Linear(64,256,bias=False,device='cuda')
        base.text_projection = nn.Linear(64,64,bias=False,device='cuda')
        nn.init.zeros_(base.graph_input.weight)
        nn.init.zeros_(base.text_projection.weight)
    model = BalancedIdentityMetricStudent(base, 'pre', .1)
    model.core = ResidentTypedRegulatoryCore(base, env.episodes, seed, 'regulatory', 64, .05, cis_gate='learned')
    configure_ag_route(model.core, 'context_modulation', .1)
    monitor = torch.randperm(len(env.keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(718181)
        torch.cuda.manual_seed(718181)
        model.activity = MechanismActivity(env.mechanism_graph)
        model.activity.calibrate(monitor)
        model.shared_decoder = SignedActivitySharedDecoder(env.context['decoder'],len(model.activity.outputs))
    model.eval()
    with torch.no_grad():
        calibration = model.shared_decoder.calibrate(coefficient_query(model,env,monitor),model.activity(monitor))
    receipt = dict(common_core_sha256=state_sha256(model.core.state_dict().items()),
                   unified_state_sha256=state_sha256(model.state_dict().items()),calibration=calibration,
                   predictor_checkpoint_loads=0)
    model.activity.execution = 'fused'
    model.activity.enabled = True
    model.activity.shuffled = False
    model.shared_decoder.execution = 'contracted'
    with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(771199)
        torch.cuda.manual_seed(771199)
        head = ProgramSharedDecoder.expand(model.shared_decoder)
        head.activity_gain.zero_()
        head = AdaptiveProgramDecoder.from_decoder(head, True)
        model.shared_decoder = head
        spec = dict(id=f'B{head.basis.shape[1]}_S{program_rank}',program_enabled=True,
                    rank=program_rank,depth=0,assignments='real',basis='joint_shared_response')
        program = SharedBasisPrograms(model.activity,env.mechanism_graph,spec,{},model.core,head)
        model.activity = program
        basis = head.basis[:,:program_rank]
        rows = torch.arange(len(env.keys),device='cuda')
        activity = torch.cat([program.activities(q) for q in rows.split(128)])
        target = (env.targets['fit'].float()@basis).to(activity.dtype)
        chol = torch.linalg.cholesky(activity@activity.T+.01*len(activity)*torch.eye(len(activity),device='cuda'))
        u = activity.T@torch.cholesky_solve(target,chol)
        program.U.copy_(u/spectral(u).clamp_min(1e-12))
        program.V.copy_(torch.eye(head.basis.shape[1],device='cuda')[:,:program_rank])
        rms = ((activity@program.U)@program.gene_basis().T).square().mean(1).sqrt()
        program.field_scale.copy_(rms[rms>1e-12].median().clamp_min(1e-12))
        program.constrain()
        program_calibration = calibrate_program(model,coefficient_query(model,env,monitor),monitor)
    return model, dict(initialization=receipt,calibration=program_calibration)


def optimizers(model):
    context = [p for n,p in model.named_parameters() if n.endswith('.context_weight')]
    context_ids = {id(p) for p in context}
    backbone = list(model.core.student.parameters())+model.core.graph_parameters()
    groups = [dict(params=[p for p in backbone if p.requires_grad and id(p) not in context_ids],
                   lr=.001,weight_decay=.0001,multiplier=1.,role='backbone'),
              dict(params=[model.matrix],lr=.0003,weight_decay=0.,multiplier=.3,role='backbone'),
              dict(params=[model.log_temperature],lr=.0001,weight_decay=0.,multiplier=.1,role='backbone'),
              dict(params=[model.log_family_interaction_ratio],lr=.03,weight_decay=0.,multiplier=30.,role='backbone'),
              dict(params=list(model.activity.parameters())+[p for n,p in model.shared_decoder.named_parameters()
                   if n not in ('activity_gain','basis')],lr=.001,weight_decay=0.,multiplier=1.,role='mechanism'),
              dict(params=context,lr=.001,weight_decay=0.,multiplier=1.,role='context'),
              dict(params=[model.shared_decoder.basis],lr=0.,weight_decay=0.,role='basis')]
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


@torch.no_grad()
def predict_split(model, env, split, rows=None):
    model.eval()
    if rows is None:
        rows = torch.arange(len(env.context['student_features'][split]),device=env.keys.device)
    saved = model.log_temperature.clone()
    try:
        model.log_temperature.add_(math.log(TEMPERATURE_MULTIPLIER))
        with model.core.reuse_evidence():
            basis = model.activity.gene_basis()
            predictions = []
            for ix in rows.split(128):
                identity = env.context['student_features'][split][ix]
                query = model.query(identity,prepare(env.episodes,env.episodes.roots[split][ix]))
                coefficient,_ = model.retrieve(query,identity,env.context['student_features']['fit'],env.keys,
                                                env.context['memory'],ix if split=='fit' else None)
                predictions.append(program_predict(model,coefficient,ix+env.offsets[split],basis)+env.shifts[split][ix])
            return torch.cat(predictions)
    finally:
        model.log_temperature.copy_(saved)
