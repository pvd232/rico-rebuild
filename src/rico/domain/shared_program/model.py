"""Explicit construction and inference for the response-context/program model."""
from __future__ import annotations
import copy
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from rico.domain.balanced_identity_metric import BalancedIdentityMetricStudent
from .query import RetrievalQuery
from .graph import ResponseContextEncoder
from .context import configure_context
from .decoder import FixedBasisDecoder
from .programs import ProcessProgramEncoder, spectral
from .architecture import Architecture
from .unified import UnifiedBiologicalGraph, UnifiedMetricStudent
from .learned_proxy import GraphProxyHead
from .corum_annotation import CorumAnnotation
from .annotation_transfer import TypedAnnotationMessages
from .biological import MembershipEncoder, biological_environment
from .experimental.loadings import RegulatoryLoadings
from rico.domain.regulatory_gain_control import evidence_maps, project_spectral_ball_
from .serialization import seed_all, state_sha256

TEMPERATURE_MULTIPLIER = .975


def prepare(episodes, roots, hidden=None):
    if hidden is not None:
        # The resident core assembles masked packs itself; avoid doing it twice.
        return dict(roots=roots,hidden=hidden,pack_chunk=64)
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
    with biological_environment(model,env) as env:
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
        head.activity_gain.zero_()
        head.activity_gain[0] = gain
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
    return dict(target=target, achieved=achieved, gain=head.activity_gain.tolist())


def construct_model(data, env, seed, program_rank=32, propagation_depth=0, architecture=None):
    """Fresh predictor with fixed response basis and explicit process readout."""
    device = env.context['decoder'].device
    rng_devices = [device.index or 0] if device.type == 'cuda' else []
    architecture = architecture or Architecture()
    architecture.validate(program_rank)
    seed_all(seed+23)
    base = nn.Module()
    input_width=(architecture.unified_width or 176)+(112 if architecture.interaction_bypass!='off' else 0)
    base.student = RetrievalQuery(input_width).to(device)
    if architecture.interaction_bypass!='off':
        with torch.no_grad():
            base.student.body[0].weight[:,176:].div_(data.interaction_scalar)
    if not architecture.unified_width:
        with torch.no_grad():
            base.student.body[0].weight[:,64:].div_(data.interaction_scalar)
    with torch.random.fork_rng(devices=rng_devices):
        base.graph_input = nn.Linear(64,256,bias=False,device=device)
        base.text_projection = nn.Linear(64,64,bias=False,device=device)
        nn.init.zeros_(base.graph_input.weight)
        nn.init.zeros_(base.text_projection.weight)
    model = (UnifiedMetricStudent(base,input_width) if architecture.unified_width
             else BalancedIdentityMetricStudent(base, 'pre', .1))
    model.core = ResponseContextEncoder(base, env.episodes, seed, 'regulatory', 64, .05, cis_gate='learned')
    model.core.heterograph_enabled = architecture.heterograph_enabled
    configure_context(model.core, architecture.ag_context)
    if architecture.unified_width:
        model.core.interaction_bypass=architecture.interaction_bypass
        # Both arms calibrate on zero bypass for exactly identical initial weights.
        model.core._initializing_bypass=architecture.interaction_bypass!='off'
        model.core.unified = UnifiedBiologicalGraph(env.context['unified_inputs'],env.episodes.text,architecture.unified_width,architecture.annotation_mode)
        model.core.unified.annotation.requires_grad_(architecture.annotation_trainable)
        model.core.prior_to_response = nn.Linear(architecture.unified_width,64,bias=False,device=device)
        model.core.proxy_mode=architecture.proxy_mode
        if architecture.proxy_mode!='off':
            with torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(seed+9307)
                model.core.proxy_head=GraphProxyHead(architecture.unified_width,device)
            # Both arms initialize/calibrate using the same fixed proxy path.
            model.core._initializing_proxy=True
        model.core.active[0]=False
        for layer in model.core.layers:layer.messages['interaction'].requires_grad_(False)
    if architecture.corum_annotation != 'off':
        model.core.corum_annotation = CorumAnnotation(data, env).to(device)
    if architecture.graph_annotation != 'off':
        model.core.typed_annotation = TypedAnnotationMessages(
            data, env.context['graph_annotation_inputs'], architecture.graph_annotation).to(device)
    if architecture.identity_encoder != 'prepared_family64':
        model.biological = MembershipEncoder(env.context['biological_inputs'],seed=seed+8801,
            shuffled=architecture.identity_encoder=='biological_shuffled')
    monitor = torch.randperm(len(env.keys),device=device,generator=torch.Generator(device=device).manual_seed(142161))[:128]
    model.eval()
    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(771199)
        torch.cuda.manual_seed(771199)
        model.shared_decoder = FixedBasisDecoder(env.context['decoder'],architecture.program_fields)
        model.activity = ProcessProgramEncoder(env.mechanism_graph,env.context['decoder'],program_rank,
            depth=propagation_depth,fields=architecture.program_fields,fallback=architecture.process_fallback)
    with torch.no_grad():
        coefficients = coefficient_query(model,env,monitor)
        initialization = model.shared_decoder.initialize(coefficients)
        program = model.activity
        basis = model.shared_decoder.basis[:,:program_rank]
        rows = torch.arange(len(env.keys),device=device)
        activity = torch.cat([program.activities(q) for q in rows.split(128)])
        target = (env.targets['fit'].float()@basis).to(activity.dtype)
        chol = torch.linalg.cholesky(activity@activity.T+.01*len(activity)*torch.eye(len(activity),device=device))
        u = activity.T@torch.cholesky_solve(target,chol)
        program.U.copy_(u/spectral(u).clamp_min(1e-12))
        program.A.copy_(torch.eye(model.shared_decoder.basis.shape[1],device=device)[:,:program_rank])
        rms = ((activity@program.U)@program.gene_basis().T).square().mean(1).sqrt()
        program.field_scale.copy_(rms[rms>1e-12].median().clamp_min(1e-12))
        program.constrain()
        if architecture.loading_conditioner != 'off':
            with torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(seed+61971)
                model.activity.loading_conditioner = RegulatoryLoadings(env.mechanism_graph,model.core,
                    program_rank,architecture.loading_conditioner,seed)
        program_calibration = (calibrate_program(model,coefficients,monitor)
            if architecture.program_enabled else dict(target=0.,achieved=0.,gain=[0.]*architecture.program_fields))
        program.enabled = architecture.program_enabled
    if architecture.proxy_mode!='off':
        model.core._initializing_proxy=False
        initialization['initial_model_sha256']=state_sha256(model.state_dict().items())
    if architecture.interaction_bypass!='off':
        model.core._initializing_bypass=False
        initialization['initial_model_sha256']=state_sha256(model.state_dict().items())
    return model, dict(initialization=initialization,calibration=program_calibration,
        propagation_depth=propagation_depth,terminal_channels_constructed=initialization['terminal_channels'],
        common_core_sha256=state_sha256(model.core.state_dict().items()))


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


@torch.no_grad()
def predict_split(model, env, split, rows=None):
    with biological_environment(model,env) as env:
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
