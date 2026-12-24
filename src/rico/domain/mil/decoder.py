"""Fixed response basis and explicitly calibrated program features."""

from __future__ import annotations

import math
from typing import NotRequired, TypedDict, override

import torch
from torch import nn
from torch.nn import functional as F

# Bound the contribution of program activities relative to the measured
# FIT response. The diagnostic reports the same bound used during calibration.
ACTIVITY_RMS_FRACTION = 0.25
ACTIVITY_GAIN_BOUND = 2.4
SPECTRAL_LIMIT = 1.5
DECODER_ROTATION_SEED = 818171


class DecoderGeometry(TypedDict):
    input_spectral: float
    output_spectral: float
    fixed_output_scale: float
    max_factor_gain_error: NotRequired[float]
    basis_learned: NotRequired[bool]
    basis_rank: NotRequired[int]
    signed_activity_gains: NotRequired[list[float]]
    mechanism_RMS_bound_in_reference_units: NotRequired[float]


class DecoderInitialization(TypedDict):
    initialization: str
    terminal_channels: int
    response_reference_RMS: float
    response_target_used: bool


class ResponseDecoderBase(nn.Module):
    basis: torch.Tensor
    factor_scale: torch.Tensor
    activity_scale: torch.Tensor
    output_scale: torch.Tensor

    def __init__(self, decoder: torch.Tensor, channels: int, width: int = 64) -> None:
        super().__init__()
        self.register_buffer("basis", decoder.detach().clone())
        self.register_buffer("factor_scale", decoder.new_ones(()))
        self.register_buffer("activity_scale", decoder.new_ones(()))
        self.register_buffer("output_scale", decoder.new_ones(()))
        d = decoder.shape[1] + channels
        self.width = min(width, d)
        self.execution = "reference"
        self.input = nn.Linear(d, self.width, bias=False, device=decoder.device)
        self.output = nn.Linear(2 * self.width, 1, bias=False, device=decoder.device)

    def features(
        self, coefficients: torch.Tensor, activity: torch.Tensor
    ) -> torch.Tensor:
        factors = 2 * coefficients[:, None, :] * self.basis[None]
        return torch.cat(
            (factors * self.factor_scale, activity * self.activity_scale), -1
        )

    def projected_features(
        self, coefficients: torch.Tensor, activity: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        """Contract batch/hidden/factor first, avoiding batch/gene/factor storage.

        (b,f) * (h,f) -> (b,h,f), then one GEMM against the fixed (g,f)
        basis. This is algebraically the same common dense input map, with all
        coefficient, activity and weight gradients retained.
        """
        n = self.basis.shape[1]
        factors = (2 * self.factor_scale * coefficients[:, None, :]) * weight[
            None, :, :n
        ]
        hidden = F.linear(factors, self.basis).transpose(1, 2)
        return hidden + F.linear(activity * self.activity_scale, weight[:, n:])

    @override
    def forward(
        self, coefficients: torch.Tensor, activity: torch.Tensor
    ) -> torch.Tensor:
        hidden = (
            self.projected_features(coefficients, activity, self.input.weight)
            if self.execution == "contracted"
            else self.input(self.features(coefficients, activity))
        )
        paired = torch.cat((F.silu(hidden), F.silu(-hidden)), -1)
        return self.output_scale * self.output(paired).squeeze(-1)

    @torch.no_grad()
    def constrain(self) -> None:
        # Absolute spectral bounds on BOTH maps, no radius around initialization.
        for weight in (self.input.weight, self.output.weight):
            u, s, vh = torch.linalg.svd(weight.double(), full_matrices=False)
            weight.sub_(
                ((u * (s - SPECTRAL_LIMIT).clamp_min(0).unsqueeze(0)) @ vh).to(
                    weight.dtype
                )
            )

    @torch.no_grad()
    def geometry(self) -> DecoderGeometry:
        return DecoderGeometry(
            input_spectral=float(torch.linalg.svdvals(self.input.weight.double())[0]),
            output_spectral=float(torch.linalg.svdvals(self.output.weight.double())[0]),
            fixed_output_scale=float(self.output_scale),
        )


class CalibratedResponseDecoder(ResponseDecoderBase):
    """Constrain each response factor's linear gain to one.

    Paired SiLU has an exactly linear odd part. Alternating projections enforce
    unit factor gains and spectral bounds while the nonlinear part learns.
    """

    @torch.no_grad()
    @override
    def constrain(self) -> None:
        super().constrain()
        wp, wm = self.output.weight.double().chunk(2, -1)
        odd = (0.5 * (wp - wm)).flatten()
        square = odd.square().sum()
        if float(square) < 1e-12:
            raise RuntimeError("Degenerate odd output map")
        n = self.basis.shape[1]
        target = torch.ones(n, device=odd.device, dtype=odd.dtype) / (
            self.factor_scale.double() * self.output_scale.double()
        )
        # Alternating projections onto two convex sets for fixed output weights:
        # the input spectral ball and exact inherited linear transfer.
        weight = self.input.weight.double()
        for _ in range(32):
            error = target - odd @ weight[:, :n]
            weight[:, :n].add_(odd[:, None] * error[None] / square)
            u, s, vh = torch.linalg.svd(weight, full_matrices=False)
            if float(s[0]) <= SPECTRAL_LIMIT + 2e-6:
                break
            weight = (u * s.clamp_max(SPECTRAL_LIMIT)[None]) @ vh
        else:
            raise RuntimeError(
                "Gain and spectral constraints did not converge; retain no invalid update"
            )
        self.input.weight.copy_(weight)

    @torch.no_grad()
    @override
    def geometry(self) -> DecoderGeometry:
        result = super().geometry()
        wp, wm = self.output.weight.double().chunk(2, -1)
        gain = (
            (0.5 * (wp - wm) @ self.input.weight.double()).flatten()[
                : self.basis.shape[1]
            ]
            * self.output_scale.double()
            * self.factor_scale.double()
        )
        result["max_factor_gain_error"] = float((gain - 1).abs().max())
        assert result["max_factor_gain_error"] < 2e-5
        return result


class FixedBasisDecoder(CalibratedResponseDecoder):
    """Common decoder with a fixed D and one shared L1 program-gain budget."""

    activity_cap: torch.Tensor
    response_rms: torch.Tensor

    def __init__(self, basis: torch.Tensor, fields: int = 1, width: int = 64) -> None:
        super().__init__(basis, fields, width)
        self.execution = "contracted"
        self.activity_gain = nn.Parameter(basis.new_zeros(fields))
        self.register_buffer("activity_cap", basis.new_ones(fields))
        self.register_buffer("response_rms", basis.new_ones(()))

    def activity_weights(self, logits: torch.Tensor | None = None) -> torch.Tensor:
        """Redistribute the signed global L1 gain budget over fields per query.

        Equal logits recover the global gains. Routing cannot change their total
        absolute gain, and an empty global budget remains zero.
        """
        gain = self.activity_gain / self.activity_gain.abs().sum().clamp_min(1.0)
        if logits is not None:
            weighted = logits.softmax(dim=-1) * gain
            mass = weighted.abs().sum(dim=-1, keepdim=True)
            normalizer = torch.where(mass > 0, mass, torch.ones_like(mass))
            redistributed = (weighted / normalizer) * gain.abs().sum()
            # Recover the neutral route if the available mass is zero, including
            # when softmax underflow masks all nonzero global gains.
            gain = torch.where(mass > 0, redistributed, gain)
        return gain * self.activity_cap

    def effective_weight(self) -> torch.Tensor:
        n = self.basis.shape[1]
        direction = F.normalize(self.input.weight[:, n:], dim=0, eps=1e-12)
        return torch.cat(
            (self.input.weight[:, :n], direction * self.activity_weights()[None]), 1
        )

    @override
    def forward(
        self,
        coefficients: torch.Tensor,
        activity: torch.Tensor,
        *,
        gate_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if gate_logits is None:
            hidden = self.projected_features(
                coefficients, activity, self.effective_weight()
            )
        else:
            # Apply the redistributed weights before projecting process fields.
            # The global budget has already been applied; do not multiply it twice.
            n = self.basis.shape[1]
            direction = F.normalize(self.input.weight[:, n:], dim=0, eps=1e-12)
            weight = torch.cat((self.input.weight[:, :n], direction), dim=1)
            activity = activity * self.activity_weights(gate_logits)[:, None, :]
            hidden = self.projected_features(coefficients, activity, weight)
        return self.output_scale * self.output(
            torch.cat((F.silu(hidden), F.silu(-hidden)), -1)
        ).squeeze(-1)

    @torch.no_grad()
    def initialize(self, coefficients: torch.Tensor) -> DecoderInitialization:
        """Initialize 2 c D^T using FIT retrieval inputs; program gains start at zero."""
        n = self.basis.shape[1]
        if n < self.width:
            raise ValueError("Response rank must cover decoder width")
        factors = 2 * coefficients[:, None] * self.basis[None]
        self.factor_scale.copy_(
            factors.square().sum(-1).mean().clamp_min(1e-20).rsqrt()
        )
        self.activity_scale.fill_(1.0)
        self.response_rms.copy_(
            (2 * coefficients @ self.basis.T).square().mean().sqrt()
        )
        generator = torch.Generator(device=coefficients.device).manual_seed(
            DECODER_ROTATION_SEED
        )
        vector = torch.ones(n, device=coefficients.device) / self.factor_scale
        norm = vector.norm()
        seed = torch.randn(
            n, self.width, device=coefficients.device, generator=generator
        )
        seed[:, 0] = vector / norm
        q, _ = torch.linalg.qr(seed, mode="reduced")
        rotation, _ = torch.linalg.qr(
            torch.randn(
                self.width, self.width, device=coefficients.device, generator=generator
            )
        )
        projection = rotation @ q.T
        linear = projection @ vector / norm
        self.input.weight[:, :n].copy_(projection)
        self.output.weight.copy_(torch.cat((linear, -linear))[None] / math.sqrt(2))
        self.output_scale.copy_(norm * math.sqrt(2))
        self.input.weight[:, n:].copy_(F.normalize(linear, dim=0)[:, None])
        self.activity_gain.zero_()
        self.activity_cap.fill_(
            ACTIVITY_RMS_FRACTION
            * self.response_rms
            / (ACTIVITY_GAIN_BOUND * self.output_scale * self.activity_scale)
        )
        self.constrain()
        zero = coefficients.new_zeros(
            len(coefficients), len(self.basis), len(self.activity_gain)
        )
        torch.testing.assert_close(
            self(coefficients, zero),
            2 * coefficients @ self.basis.T,
            rtol=2e-4,
            atol=2e-6,
        )
        return DecoderInitialization(
            initialization="response_only",
            terminal_channels=0,
            response_reference_RMS=float(self.response_rms),
            response_target_used=False,
        )

    @torch.no_grad()
    @override
    def constrain(self) -> None:
        self.activity_gain.div_(self.activity_gain.abs().sum().clamp_min(1.0))
        n = self.basis.shape[1]
        sign = torch.where(self.activity_gain < 0, -1.0, 1.0)
        old = F.normalize(self.input.weight[:, n:], dim=0, eps=1e-12)
        self.input.weight.copy_(self.effective_weight())
        super().constrain()
        column = self.input.weight[:, n:].clone()
        norm = column.norm(dim=0)
        self.activity_gain.copy_(sign * norm / self.activity_cap)
        self.activity_gain.div_(self.activity_gain.abs().sum().clamp_min(1.0))
        direction = sign[None] * F.normalize(column, dim=0, eps=1e-12)
        self.input.weight[:, n:].copy_(
            torch.where((norm > 1e-12)[None], direction, old)
        )

    @torch.no_grad()
    @override
    def geometry(self) -> DecoderGeometry:
        raw = self.input.weight.clone()
        try:
            self.input.weight.copy_(self.effective_weight())
            result = super().geometry()
        finally:
            self.input.weight.copy_(raw)
        result.update(
            basis_learned=False,
            basis_rank=self.basis.shape[1],
            signed_activity_gains=self.activity_gain.tolist(),
            mechanism_RMS_bound_in_reference_units=float(
                ACTIVITY_GAIN_BOUND
                * self.output_scale
                * self.activity_scale
                * (self.activity_gain.abs() * self.activity_cap).sum()
                / self.response_rms
            ),
        )
        return result
