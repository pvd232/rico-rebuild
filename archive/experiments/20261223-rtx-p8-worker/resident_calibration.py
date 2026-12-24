"""Initialize and constrain the pinned P7 decoder and its six program fields."""

import copy
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from resident_decoder import constrain_resident, spectral_clip
from resident_initialization import symmetric_eigen
from rico.domain.mil.decoder import CalibratedResponseDecoder, FixedBasisDecoder
from rico.domain.mil.programs import ProcessProgramEncoder


@torch.no_grad()
def initialize_decoder(head: FixedBasisDecoder, coefficients: Tensor) -> None:
    """Initialize the original linear FIT response map without host scalar export."""
    n = head.basis.shape[1]
    factor = 2 * coefficients[:, None] * head.basis[None]
    head.factor_scale.copy_(factor.square().sum(-1).mean().clamp_min(1e-20).rsqrt())
    head.activity_scale.fill_(1)
    head.response_rms.copy_((2 * coefficients @ head.basis.T).square().mean().sqrt())
    generator = torch.Generator(device=coefficients.device).manual_seed(818171)
    unit = torch.ones(n, device=coefficients.device) / head.factor_scale
    norm = unit.norm()
    seed = torch.randn(n, head.width, device=coefficients.device, generator=generator)
    seed[:, 0] = unit / norm
    q, _ = torch.linalg.qr(seed, mode="reduced")
    rotation, _ = torch.linalg.qr(
        torch.randn(head.width, head.width, device=coefficients.device, generator=generator)
    )
    projection = rotation @ q.T
    linear = projection @ unit / norm
    head.input.weight[:, :n].copy_(projection)
    head.output.weight.copy_(torch.cat((linear, -linear))[None] / math.sqrt(2))
    head.output_scale.copy_(norm * math.sqrt(2))
    head.input.weight[:, n:].copy_(F.normalize(linear, dim=0)[:, None])
    head.activity_gain.zero_()
    cap = 0.25 * head.response_rms / (2.4 * head.output_scale * head.activity_scale)
    head.activity_cap.copy_(cap.expand_as(head.activity_cap))
    head.constrain()


def initialize_program(program: ProcessProgramEncoder, fit_truth: Tensor, basis: Tensor) -> None:
    """Apply the P7 two-step FIT descent, field scaling, and spectral limits."""
    rows = torch.arange(len(fit_truth), device=fit_truth.device)
    features = torch.cat([program.activities(block) for block in rows.split(128)])
    target = (fit_truth.float() @ basis).double()
    splits = getattr(program, "sizes")
    groups = zip(features.split(splits, 1), program.U.split(splits, 0), program.A.chunk(6, 1), strict=True)
    for field, (activity, u, v) in enumerate(groups):
        x = activity.double()
        gram = x.T @ x if x.shape[1] < x.shape[0] else x @ x.T
        eigenvalues, _ = symmetric_eigen(gram, vectors=False)
        maximum = eigenvalues[0]
        torch.ops.aten._assert_async.msg(maximum > 0, "Inactive FIT program field")
        rate = maximum.reciprocal()
        estimate = rate * (x.T @ target)
        estimate = (estimate + rate * (x.T @ (target - x @ estimate))).to(u.dtype)
        _, norm = spectral_clip(estimate.double(), 1.5)
        u.copy_(estimate / norm.clamp_min(1e-12))
        v.copy_(torch.eye(v.shape[0], device=v.device)[:, :v.shape[1]])
        rms = ((activity @ u) @ basis.T).square().mean(1).sqrt()
        usable = rms > 1e-12
        index = (usable.sum() - 1).clamp_min(0).div(2, rounding_mode="floor")
        median = rms.masked_fill(~usable, torch.inf).sort().values.gather(0, index.reshape(1))[0]
        torch.ops.aten._assert_async.msg(usable.any(), "Missing FIT program scale")
        program.field_scale[field].copy_(median.clamp_min(1e-12))
    constrain_program(program)


@torch.no_grad()
def constrain_program(program: ProcessProgramEncoder) -> None:
    """Apply field-wise spectral scaling using the resident solver."""
    weights = (*program.U.split(getattr(program, "sizes"), 0), *program.A.chunk(6, 1))
    for weight in weights:
        _, maximum = spectral_clip(weight.double(), 1.5)
        weight.div_((maximum / 1.5).clamp_min(1.0))


@torch.no_grad()
def calibrate_gain(head: FixedBasisDecoder, coefficients: Tensor, activity: Tensor) -> None:
    """Choose the first P7 share vector that reaches the fixed influence target."""
    candidates = head.activity_gain.new_tensor([
        [.22, .10, .04, .56, .04, .04], [.12, .05, .01, .78, .02, .02],
        [.01, .01, .01, .95, .01, .01], [.00, .00, .00, 1., .00, .00],
    ])
    frozen = copy.deepcopy(head.state_dict())
    target = 0.05

    def trial(shares: Tensor, gain: Tensor) -> Tensor:
        head.load_state_dict(frozen)
        head.activity_gain.copy_(shares * gain)
        head.constrain()
        delta = head(coefficients, activity) - head(coefficients, torch.zeros_like(activity))
        return delta.square().mean().sqrt() / head.response_rms

    one = head.activity_gain.new_ones(())
    supported = torch.stack([trial(candidate, one) >= target for candidate in candidates])
    torch.ops.aten._assert_async.msg(supported.any(), "No P7 calibration share reaches the target")
    index = supported.long().argmax().reshape(1)
    selected = candidates.index_select(0, index).squeeze(0)
    lo, hi = torch.zeros_like(one), one
    for _ in range(20):
        midpoint = (lo + hi) / 2
        too_small = trial(selected, midpoint) < target
        lo, hi = torch.where(too_small, midpoint, lo), torch.where(too_small, hi, midpoint)
    achieved = trial(selected, (lo + hi) / 2)
    torch.ops.aten._assert_async.msg((achieved - target).abs() < 2e-5, "Invalid P7 calibration")


def install_constraint() -> None:
    """Use the resident calibrated constraint in the private P7 worker process."""
    setattr(CalibratedResponseDecoder, "constrain", constrain_resident)
