"""Initialize the MIL predictor and calibrate its response decoder."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from functools import partial
from typing import Any, cast

import torch
from torch import nn

from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval

from .config import ModelConfig
from .context import configure_context
from .decoder import FixedBasisDecoder
from .graph_encoder import RegulatoryGraphEncoder
from .inference import TEMPERATURE_MULTIPLIER, coefficient_query
from .inputs import PreparedResponseData, ResponseEnvironment
from .learned_identity import GFeatures, LearnedIdentity, install_features
from .programs import ProcessProgramEncoder, program_encoder, spectral
from .query import QueryBackbone
from .serialization import seed_all, state_sha256

# Each replicate initializes the query backbone with a distinct seed.
# Pair the monitored FIT subset and decoder draws across all seeds.
BACKBONE_SEED_OFFSET = 23
MONITOR_SEED = 142161
DECODER_SEED = 771199
INITIAL_REGULATORY_SHARE = 0.05
PROGRAM_CALIBRATION_TARGET = 0.05
ACTIVITY_RIDGE = 0.01


def _program_rms(
    head: FixedBasisDecoder,
    state: Mapping[str, torch.Tensor],
    coefficients: torch.Tensor,
    activity: torch.Tensor,
    shares: torch.Tensor,
    gain: float,
) -> float:
    """Measure the contribution of process activities relative to the FIT response RMS.

    Each bisection step starts from the same decoder weights. The last
    step leaves the calibrated gain in the model.
    """
    head.load_state_dict(state)
    head.activity_gain.copy_(shares * gain)
    head.constrain()
    return float(
        (head(coefficients, activity) - head(coefficients, torch.zeros_like(activity)))
        .square()
        .mean()
        .sqrt()
        / head.response_rms
    )


def _calibration_shares(
    head: FixedBasisDecoder,
    state: Mapping[str, torch.Tensor],
    coefficients: torch.Tensor,
    activity: torch.Tensor,
    target: float,
) -> torch.Tensor:
    """Choose the first source allocation that can reach the declared FIT influence."""
    if head.activity_gain.numel() == 1:
        return head.activity_gain.new_ones(1)
    candidates = (
        (0.22, 0.10, 0.04, 0.56, 0.04, 0.04),
        (0.12, 0.05, 0.01, 0.78, 0.02, 0.02),
        (0.01, 0.01, 0.01, 0.95, 0.01, 0.01),
        (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    )
    for candidate in candidates:
        shares = head.activity_gain.new_tensor(candidate)
        if _program_rms(head, state, coefficients, activity, shares, 1.0) >= target:
            return shares
    raise ValueError("No process gain allocation reaches the calibration target")


@torch.no_grad()
def calibrate_program(
    model: PriorWeightedDonorRetrieval,
    coefficients: torch.Tensor,
    rows: torch.Tensor,
    target: float = PROGRAM_CALIBRATION_TARGET,
) -> dict[str, float | list[float]]:
    head = model.shared_decoder
    activity = model.activity(rows)
    if model.activity.routing == "historical_sigmoid":
        activity = activity * 0.9
    state = copy.deepcopy(head.state_dict())
    shares = _calibration_shares(head, state, coefficients, activity, target)
    trial = partial(_program_rms, head, state, coefficients, activity, shares)
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        if trial(mid) < target:
            lo = mid
        else:
            hi = mid
    achieved = trial((lo + hi) / 2)
    if abs(achieved - target) >= 2e-5:
        raise ValueError("Program calibration could not reach the requested influence")
    return dict(target=target, achieved=achieved, gain=head.activity_gain.tolist())


def _two_step_descent(activity: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match P7's two full FIT gradient steps with the spectral step size."""
    a, y = activity.double(), target.double()
    rate = torch.linalg.eigvalsh(a @ a.T)[-1].reciprocal()
    weight = rate * (a.T @ y)
    return (weight + rate * (a.T @ (y - a @ weight))).to(activity.dtype)


@torch.no_grad()
def initialize_program(
    program: ProcessProgramEncoder, fit_targets: torch.Tensor, rank: int
) -> None:
    """Initialize each independent process field against the same FIT response basis."""
    device = program.basis.device
    basis = program.basis[:, :rank]
    rows = torch.arange(len(fit_targets), device=device)
    activity = torch.cat([program.activities(q) for q in rows.split(128)])
    target = (fit_targets.float() @ basis).to(activity.dtype)
    identity = torch.eye(program.basis.shape[1], device=device)[:, :rank]
    scales = program.field_scale.reshape(-1)
    for i, (a, u, v) in enumerate(
        zip(
            activity.split(program.sizes, 1),
            program.U.split(program.sizes, 0),
            program.A.chunk(program.fields, 1),
            strict=True,
        )
    ):
        if program.fields == 1:
            chol = torch.linalg.cholesky(
                a @ a.T + ACTIVITY_RIDGE * len(a) * torch.eye(len(a), device=device)
            )
            w = a.T @ torch.cholesky_solve(target, chol)
        else:
            if not bool(a.any()):
                raise ValueError("P7 source has no FIT process activity")
            w = _two_step_descent(a, target)
        u.copy_(w / spectral(w).clamp_min(1e-12))
        v.copy_(identity)
        loadings = program.gene_basis() if program.fields == 1 else basis
        rms = ((a @ u) @ loadings.T).square().mean(1).sqrt()
        positive = rms[rms > 1e-12]
        if len(positive) == 0:
            raise ValueError("Process field has zero FIT response")
        scales[i].copy_(positive.median().clamp_min(1e-12))
    program.constrain()


def construct_model(
    data: PreparedResponseData,
    env: ResponseEnvironment,
    seed: int,
    program_rank: int = 32,
    propagation_depth: int = 0,
    architecture: ModelConfig | None = None,
    *,
    gene_temperature_multiplier: float = TEMPERATURE_MULTIPLIER,
    learned_identity: LearnedIdentity | None = None,
) -> tuple[PriorWeightedDonorRetrieval, dict[str, object]]:
    """Fresh predictor with fixed response basis and explicit process readout."""
    device = env.context["decoder"].device
    rng_devices: list[int] = [device.index or 0] if device.type == "cuda" else []
    architecture = architecture or ModelConfig()
    architecture.validate(program_rank, propagation_depth)
    if (architecture.identity_encoder == "learned_g") != (learned_identity is not None):
        raise ValueError("G identity requires its authenticated learned source")
    if learned_identity is not None and env.layout.identity != 368:
        raise ValueError("G requires 256 annotation and 112 STRING coordinates")
    if program_rank > env.context["decoder"].shape[1]:
        raise ValueError("Program rank exceeds the fitted response basis")
    seed_all(seed + BACKBONE_SEED_OFFSET)
    base = QueryBackbone(env.layout, latent_dim=env.keys.shape[1], device=device)
    with torch.no_grad():
        cast(nn.Linear, base.student.body[0]).weight[:, env.layout.family :].div_(
            data.interaction_scalar
        )
    core = RegulatoryGraphEncoder(
        base,
        env.episodes,
        seed,
        "regulatory",
        64,
        INITIAL_REGULATORY_SHARE,
        cis_gate="learned",
    )
    model = PriorWeightedDonorRetrieval(core)
    if architecture.key_source == "direct":
        model.use_direct_coefficients(env.context["decoder"].shape[1])
    configure_context(core, architecture.ag_context)
    if learned_identity is not None:
        from rico.domain.joint_response_graph import RELATIONS

        if RELATIONS[0] != "interaction":
            raise ValueError("G PPI relation identity differs")
        core.active[0] = False
    monitor = torch.randperm(
        len(env.keys),
        device=device,
        generator=torch.Generator(device=device).manual_seed(MONITOR_SEED),
    )[:128]
    model.eval()
    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(DECODER_SEED)
        torch.cuda.manual_seed(DECODER_SEED)
        model.shared_decoder = FixedBasisDecoder(
            env.context["decoder"], architecture.program_fields
        )
        model.activity = program_encoder(
            env.mechanism_graph,
            env.context["decoder"],
            program_rank,
            architecture,
            query_width=model.response_width,
            depth=propagation_depth,
        )
    with torch.no_grad():
        coefficients = coefficient_query(
            model, env, monitor, gene_temperature_multiplier=gene_temperature_multiplier
        )
        initialization = model.shared_decoder.initialize(coefficients)
        initialize_program(model.activity, env.targets["fit"], program_rank)
        program_calibration = calibrate_program(model, coefficients, monitor)
        if not architecture.program_enabled:
            # Preserve the complete calibrated initialization; lock only its gain.
            model.shared_decoder.activity_gain.zero_()
            program_calibration = dict(
                target=0.0,
                achieved=0.0,
                gain=model.shared_decoder.activity_gain.tolist(),
            )
    # The archived G student was attached only after decoder calibration.
    model.learned_identity = learned_identity
    return model, dict(
        initialization=initialization,
        calibration=program_calibration,
        propagation_depth=propagation_depth,
        terminal_channels_constructed=initialization["terminal_channels"],
        common_core_sha256=state_sha256(model.core.state_dict().items()),
    )


def restore_selected_model(
    data: PreparedResponseData,
    saved: dict[str, Any],
    g_features: GFeatures | None = None,
) -> tuple[PriorWeightedDonorRetrieval, ResponseEnvironment]:
    """Restore the exact selected native route from its separately declared features."""
    architecture = ModelConfig(**saved["architecture"])
    state = saved["dependency"]
    learned = None
    if architecture.identity_encoder == "learned_g":
        if g_features is None:
            raise ValueError("G checkpoint requires its authenticated features")
        state = install_features(data, state, g_features)
        learned = LearnedIdentity(
            g_features["annotations"],
            data.split_rows["fit"],
            saved["model"]["learned_identity.projection"],
            state["keys"].shape[1],
            len(data.gene_ids),
        )
    elif g_features is not None:
        raise ValueError("Unexpected G features for a fixed-Family checkpoint")
    env = data.environment(state)
    model, _ = construct_model(
        data,
        env,
        saved["seed"],
        saved["program_rank"],
        saved["propagation_depth"],
        architecture,
        gene_temperature_multiplier=saved.get(
            "gene_temperature_multiplier", TEMPERATURE_MULTIPLIER
        ),
        learned_identity=learned,
    )
    model.load_state_dict(saved["model"], strict=True)
    return model, env
