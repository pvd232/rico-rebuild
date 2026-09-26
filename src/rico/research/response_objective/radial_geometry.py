"""Separate gene-space MSE derivatives from donor-mixture amplitude diagnostics.

Vectors are observed matched gene effects, not response-basis coefficients.
All derivatives include the batch and gene means used by matched_gene_mse.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


def mse_components(prediction: Tensor, target: Tensor) -> dict[str, Tensor]:
    """Split exact MSE derivatives into row-mean, radial and tangential parts.

    A zero centered prediction has no direction: its radial part is defined as
    zero and its full centered derivative remains tangential. No target is changed.
    """
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError("MSE decomposition requires aligned two-dimensional arrays")
    x = prediction.detach()
    y = target.detach()
    centered = x - x.mean(1, keepdim=True)
    norm = centered.norm(dim=1, keepdim=True)
    unit = centered / norm.clamp_min(torch.finfo(x.dtype).tiny)
    gradient = 2.0 * (x - y) / x.numel()
    mean = gradient.mean(1, keepdim=True).expand_as(gradient)
    radial = ((gradient - mean) * unit).sum(1, keepdim=True) * unit
    return {
        "full": gradient,
        "mean": mean,
        "radial": radial,
        "angular": gradient - mean - radial,
        "zero_radius": norm[:, 0] == 0,
    }


def donor_logit_gradient(
    probability: Tensor, values: Tensor, gradient: Tensor
) -> Tensor:
    """Pull an expression cotangent through a fixed-value softmax donor mixture."""
    prediction = probability @ values
    return probability * (
        gradient @ values.T - (gradient * prediction).sum(1, keepdim=True)
    )


@torch.no_grad()
def mixture_metrics(
    probability: Tensor, values: Tensor, target: Tensor
) -> dict[str, Tensor]:
    """Measure per-query donor magnitudes, cancellation, pattern and exact MSE parts."""
    prediction = probability @ values
    x = prediction - prediction.mean(1, keepdim=True)
    y = target - target.mean(1, keepdim=True)
    donors = values - values.mean(1, keepdim=True)
    r = x.norm(dim=1)
    a = y.norm(dim=1)
    expected_norm = probability @ donors.norm(dim=1)
    tiny = torch.finfo(prediction.dtype).tiny
    dot = (x * y).sum(1)
    g = prediction.shape[1]
    return {
        "radius": r,
        "target_radius": a,
        "donor_mean_radius": expected_norm,
        "coherence": r / expected_norm.clamp_min(tiny),
        "matched_PD": dot / (r * a).clamp_min(1e-8),
        "mean_MSE": (prediction.mean(1) - target.mean(1)).square(),
        "radius_MSE": (r - a).square() / g,
        "angle_MSE": 2.0 * (r * a - dot) / g,
        "matched_MSE": (prediction - target).square().mean(1),
        "entropy": -(probability * probability.clamp_min(tiny).log()).sum(1),
        "zero_radius": r == 0,
    }


def flatten_gradients(gradients: tuple[Tensor, ...]) -> Tensor:
    """Flatten aligned parameter derivatives without changing their order."""
    return torch.cat([value.reshape(-1) for value in gradients])


def gradient_components(
    prediction: Tensor, target: Tensor, parameters: tuple[Tensor, ...]
) -> dict[str, Tensor]:
    """Return MSE component derivatives through the complete shared encoder."""
    parts = mse_components(prediction, target)
    result = {}
    for name in ("full", "mean", "radial", "angular"):
        derivatives = torch.autograd.grad(
            prediction, parameters, grad_outputs=parts[name], retain_graph=True
        )
        result[name] = flatten_gradients(derivatives).detach()
    error = (
        result["full"] - result["mean"] - result["radial"] - result["angular"]
    ).norm()
    scale = sum(result[name].norm() for name in ("mean", "radial", "angular"))
    if float(error) > 2e-5 * float(scale) + 1e-8:
        raise ValueError("Component pullbacks do not reconstruct the MSE derivative")
    return result


def routed_objective(
    full_loss: Tensor,
    mse: Tensor,
    prediction: Tensor,
    target: Tensor,
    weight: float,
    route: str,
    vectors: dict[str, Tensor],
) -> tuple[Tensor, dict[str, Any]]:
    """Keep forward values exact while declaring a deliberately altered derivative.

    The norm control matches the MSE parameter-gradient norm, not the final AdamW
    update. No TUNE derivative participates in routing or its normalization.
    """
    record: dict[str, Any] = {"route": route, "MSE_gradient_scale": 1.0}
    if route in ("kl_only", "full"):
        return full_loss, record
    if route == "no_radial":
        radial = mse_components(prediction, target)["radial"]
        local = (prediction * radial).sum()
        return full_loss - weight * (local - local.detach()), record
    if route == "mse_norm_matched":
        scale = float(
            (vectors["mean"] + vectors["angular"]).norm()
            / vectors["full"].norm().clamp_min(1e-30)
        )
        record["MSE_gradient_scale"] = scale
        return full_loss + weight * (scale - 1.0) * (mse - mse.detach()), record
    raise ValueError("Unknown derivative route: " + route)
