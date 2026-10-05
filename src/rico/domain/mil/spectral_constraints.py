"""Projection and directional diagnostics for the two cis evidence maps."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict, cast

import torch
from torch import nn

from rico.domain.typed_regulatory_response_graph import (
    TypedRegulatoryLayer,
    TypedRegulatoryResponseCore,
)


def evidence_maps(
    core: TypedRegulatoryResponseCore,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        cast(TypedRegulatoryLayer, core.layers[0]).region_self_projection.weight,
        cast(
            nn.Linear,
            cast(TypedRegulatoryLayer, core.layers[1]).messages["region_to_gene"].value,
        ).weight,
    )


@torch.no_grad()
def project_spectral_ball_(
    weights: Sequence[torch.Tensor], bound: float = 1.0
) -> dict[str, torch.Tensor]:
    """Nearest Frobenius projection; preserve every singular value below bound.

    Apply after the optimizer update. No forward reparameterization, RNG use,
    CPU tensor transfer, or change to optimizer moments is introduced.
    """
    if bound <= 0:
        raise ValueError("bound must be positive")
    # Clipping many singular values to the same boundary is ill-conditioned
    # for float32 CUDA singular vectors. Compute the small projection in
    # float64 on the SAME device, then cast the correction back once.
    # The state and training activations retain their original dtype.
    batch = torch.stack(tuple(weights))
    if batch.dtype in (torch.float16, torch.bfloat16, torch.float32):
        batch = batch.double()
    u, s, vh = torch.linalg.svd(batch, full_matrices=False)
    excess = (s - bound).clamp_min(0)
    correction = (u * excess.unsqueeze(-2)) @ vh
    for weight, delta in zip(weights, correction):
        weight.sub_(delta.to(weight.dtype))
    return dict(max_before=s[:, 0], removed_squared_norm=excess.square().sum(-1))


@torch.no_grad()
def map_geometry(weights: Sequence[torch.Tensor]) -> dict[str, float]:
    first, second = (w.double() for w in weights)
    s = torch.linalg.svdvals(torch.stack((first, second, second @ first)))
    return dict(
        first_max=float(s[0, 0]),
        second_max=float(s[1, 0]),
        combined_max=float(s[2, 0]),
        first_min=float(s[0, -1]),
        second_min=float(s[1, -1]),
        combined_min=float(s[2, -1]),
    )


class SignedGainPressure(TypedDict):
    first: dict[str, float]
    second: dict[str, float]
    combined_log_gain_descent: float
    combined_top_gap: float
    dominant_direction_unique: bool


@torch.no_grad()
def signed_gain_pressure(
    weights: Sequence[torch.Tensor], gradients: Sequence[torch.Tensor | None]
) -> SignedGainPressure:
    """Positive means ordinary gradient descent locally increases the gain.

    This is an objective derivative. Adam momentum/preconditioning is measured
    separately using actual parameter changes, not attributed to this gradient.
    """
    first, second = weights
    g1, g2 = [
        torch.zeros_like(w) if g is None else g for w, g in zip(weights, gradients)
    ]
    u, s, vh = torch.linalg.svd(second @ first, full_matrices=False)
    left, right = u[:, 0], vh[0]
    ds1 = torch.outer(second.T @ left, right)
    ds2 = torch.outer(left, first @ right)
    per_map = []
    for w, g in zip(weights, (g1, g2)):
        uw, sw, vhw = torch.linalg.svd(w, full_matrices=False)
        dominant = sw[0] * torch.outer(uw[:, 0], vhw[0])
        per_map.append(
            dict(
                log_scale_pressure=float(-(g * w).sum()),
                dominant_mode_pressure=float(-(g * dominant).sum()),
                gradient_norm=float(g.norm()),
                top_gap=float(sw[0] - sw[1]),
            )
        )
    return SignedGainPressure(
        first=per_map[0],
        second=per_map[1],
        combined_log_gain_descent=float(
            -((g1 * ds1).sum() + (g2 * ds2).sum()) / s[0].clamp_min(1e-20)
        ),
        combined_top_gap=float(s[0] - s[1]),
        dominant_direction_unique=bool((s[0] - s[1]) > 1e-5 * s[0]),
    )
