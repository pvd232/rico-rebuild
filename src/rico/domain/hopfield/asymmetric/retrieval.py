"""Asymmetric query/key views and the frozen retrieval grid."""

from __future__ import annotations

import torch
from torch.nn import functional as F

REGIMES = (
    ("adaptive_current", True, 0.055, 0.05, 0.40, 0.70),
    ("adaptive_moderate", True, 0.055, 0.04, 0.30, 0.70),
    ("fixed_040", False, 0.040, 0.05, 0.40, 0.70),
    ("fixed_055", False, 0.055, 0.05, 0.40, 0.70),
    ("fixed_070", False, 0.070, 0.05, 0.40, 0.70),
)

TOPKS = (200, 300, 400, 600, 800, 960, 1200, 1600)


def views(family: torch.Tensor, response: torch.Tensor | None = None) -> torch.Tensor:
    """Keep the shared 192-input encoder and donor layout fixed across widths.

    The original query is [zeros, zeros, Family64]. A wider query uses
    the unused first block for coordinates 65–128. The donor remains
    [zeros, observed response, zeros], so its projection is unchanged.
    """
    if family.ndim == 2 and family.shape[1] == 128 and response is None:
        first, extra = family.split(64, dim=1)
        return torch.cat((extra, torch.zeros_like(first), first), dim=1)
    if family.ndim != 2 or family.shape[1] != 64:
        raise ValueError("Family64 must be n by 64")
    zero = torch.zeros_like(family)
    if response is not None and response.shape != family.shape:
        raise ValueError("FIT response and identity axes differ")
    return torch.cat((zero, zero if response is None else response, family), dim=1)


def calibrated_weights(
    sim: torch.Tensor, policy: dict, bonus: torch.Tensor | None = None
) -> torch.Tensor:
    """A score bonus changes ranking; adaptive temperature still uses the base cosine."""
    _, adaptive, temp, tmin, tmax, theta = next(
        r for r in REGIMES if r[0] == policy["regime"]
    )
    score = sim if bonus is None else sim + bonus
    selected = torch.topk(score, k=min(int(policy["topk"]), score.shape[1]), dim=1)
    if adaptive:
        maxsim = sim.max(1, keepdim=True).values
        tau = tmin + (tmax - tmin) * torch.sigmoid(25 * (theta - maxsim))
    else:
        tau = torch.full((len(sim), 1), temp, device=sim.device, dtype=sim.dtype)
    return torch.zeros_like(sim).scatter(
        1, selected.indices, F.softmax(selected.values / tau, dim=1)
    )
