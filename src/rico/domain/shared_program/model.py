"""Construction and calibration of the current MIL model."""
from __future__ import annotations
import copy
import torch
from torch import nn
from rico.domain.balanced_identity_metric import BalancedIdentityMetricStudent
from .query import RetrievalQuery
from .graph import ResponseContextEncoder
from .context import configure_context
from .decoder import FixedBasisDecoder
from .programs import ProcessProgramEncoder, spectral
from .architecture import Architecture
from .serialization import seed_all, state_sha256
# Preserve the established import API for callers and archived drivers.
from .inference import prepare, program_predict, coefficient_query, predict_split, TEMPERATURE_MULTIPLIER
from .optimization import optimizers, constrain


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
    if architecture and architecture.unified_width:
        from rico.domain.shared_program.archive.unified import UnifiedBiologicalGraph, UnifiedMetricStudent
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
            from rico.domain.shared_program.archive.learned_proxy import GraphProxyHead
            with torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(seed+9307)
                model.core.proxy_head=GraphProxyHead(architecture.unified_width,device)
            # Both arms initialize/calibrate using the same fixed proxy path.
            model.core._initializing_proxy=True
        model.core.active[0]=False
        for layer in model.core.layers:layer.messages['interaction'].requires_grad_(False)
    if architecture.corum_annotation != 'off':
        from rico.domain.shared_program.archive.corum_annotation import CorumAnnotation
        model.core.corum_annotation = CorumAnnotation(data, env).to(device)
    if architecture.graph_annotation != 'off':
        from rico.domain.shared_program.archive.annotation_transfer import TypedAnnotationMessages
        model.core.typed_annotation = TypedAnnotationMessages(
            data, env.context['graph_annotation_inputs'], architecture.graph_annotation).to(device)
    if architecture.identity_encoder != 'prepared_family64':
        from rico.domain.shared_program.archive.biological import MembershipEncoder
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
            from rico.domain.shared_program.archive.loadings import RegulatoryLoadings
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
