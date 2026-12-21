"""Initialize the MIL predictor and calibrate its response decoder."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from functools import partial
from typing import cast

import torch
from torch import nn

from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval

from .config import ModelConfig
from .context import configure_context
from .decoder import FixedBasisDecoder
from .graph_encoder import RegulatoryGraphEncoder
from .inference import TEMPERATURE_MULTIPLIER, coefficient_query
from .inputs import PreparedResponseData, ResponseEnvironment
from .programs import ProcessProgramEncoder, spectral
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
    gain: float,
) -> float:
    """Measure the contribution of process activities relative to the FIT response RMS.

    Each bisection step starts from the same decoder weights. The last
    step leaves the calibrated gain in the model.
    """
    head.load_state_dict(state)
    head.activity_gain.zero_()
    head.activity_gain[0] = gain
    head.constrain()
    return float(
        (head(coefficients, activity) - head(coefficients, torch.zeros_like(activity)))
        .square()
        .mean()
        .sqrt()
        / head.response_rms
    )


@torch.no_grad()
def calibrate_program(
    model: PriorWeightedDonorRetrieval,
    coefficients: torch.Tensor,
    rows: torch.Tensor,
    target: float = PROGRAM_CALIBRATION_TARGET,
) -> dict[str, float | list[float]]:
    head = model.shared_decoder
    activity = model.activity(rows)
    state = copy.deepcopy(head.state_dict())

    trial = partial(_program_rms, head, state, coefficients, activity)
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


def construct_model(
    data: PreparedResponseData,
    env: ResponseEnvironment,
    seed: int,
    program_rank: int = 32,
    propagation_depth: int = 0,
    architecture: ModelConfig | None = None,
    *,
    gene_temperature_multiplier: float = TEMPERATURE_MULTIPLIER,
) -> tuple[PriorWeightedDonorRetrieval, dict[str, object]]:
    """Fresh predictor with fixed response basis and explicit process readout."""
    device = env.context["decoder"].device
    rng_devices: list[int] = [device.index or 0] if device.type == "cuda" else []
    architecture = architecture or ModelConfig()
    architecture.validate(program_rank)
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
    configure_context(core, architecture.ag_context)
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
        model.activity = ProcessProgramEncoder(
            env.mechanism_graph,
            env.context["decoder"],
            program_rank,
            depth=propagation_depth,
            fields=architecture.program_fields,
            fallback=architecture.process_fallback,
        )
    with torch.no_grad():
        coefficients = coefficient_query(
            model, env, monitor, gene_temperature_multiplier=gene_temperature_multiplier
        )
        initialization = model.shared_decoder.initialize(coefficients)
        program = model.activity
        basis = model.shared_decoder.basis[:, :program_rank]
        rows = torch.arange(len(env.keys), device=device)
        activity = torch.cat([program.activities(q) for q in rows.split(128)])
        target = (env.targets["fit"].float() @ basis).to(activity.dtype)
        chol = torch.linalg.cholesky(
            activity @ activity.T
            + ACTIVITY_RIDGE * len(activity) * torch.eye(len(activity), device=device)
        )
        u = activity.T @ torch.cholesky_solve(target, chol)
        program.U.copy_(u / spectral(u).clamp_min(1e-12))
        program.A.copy_(
            torch.eye(model.shared_decoder.basis.shape[1], device=device)[
                :, :program_rank
            ]
        )
        rms = ((activity @ program.U) @ program.gene_basis().T).square().mean(1).sqrt()
        program.field_scale.copy_(rms[rms > 1e-12].median().clamp_min(1e-12))
        program.constrain()
        program_calibration = calibrate_program(model, coefficients, monitor)
    return model, dict(
        initialization=initialization,
        calibration=program_calibration,
        propagation_depth=propagation_depth,
        terminal_channels_constructed=initialization["terminal_channels"],
        common_core_sha256=state_sha256(model.core.state_dict().items()),
    )
