"""FIT-only response-neighborhood teacher and entropy calibration."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def entropy(probability: Tensor) -> float:
    """Return mean categorical entropy over the donor axis in natural-log units."""
    return float(-(probability * probability.clamp_min(1e-30).log()).sum(1).mean())


def probabilities(similarity: Tensor, temperature: float, self_exclude: bool) -> Tensor:
    """Apply a fixed temperature, excluding FIT self donors before normalization."""
    logits = similarity / temperature
    if self_exclude:
        logits = logits.clone()
        logits.fill_diagonal_(-1e9)
        selected = torch.topk(logits, k=len(logits) - 1, dim=1)
        return torch.zeros_like(logits).scatter(
            1, selected.indices, selected.values.softmax(1)
        )
    return logits.softmax(1)


def matching_temperature(similarity: Tensor, target_entropy: float) -> float:
    """Calibrate mean FIT teacher entropy by a bounded deterministic scalar search."""
    low, high = 0.0001, 2.0
    if (
        not entropy(probabilities(similarity, low, True))
        <= target_entropy
        <= entropy(probabilities(similarity, high, True))
    ):
        raise ValueError("FIT entropy is outside the declared temperature bracket")
    for _ in range(32):
        middle = (low * high) ** 0.5
        if entropy(probabilities(similarity, middle, True)) < target_entropy:
            low = middle
        else:
            high = middle
    temperature = (low * high) ** 0.5
    if (
        abs(entropy(probabilities(similarity, temperature, True)) - target_entropy)
        > 1e-5
    ):
        raise ValueError("FIT entropy calibration did not reach tolerance")
    return temperature


@torch.no_grad()
def donor_reference(coordinates: Tensor, temperature: float = 0.043) -> Tensor:
    """Return the self-excluding FIT coordinate teacher at the reference temperature.

    Its entropy sets the response teacher's temperature. Sorting the other
    donors before softmax preserves the original coordinate-teacher reduction.
    """
    if coordinates.ndim != 2 or coordinates.shape[0] < 2 or coordinates.shape[1] == 0:
        raise ValueError("The coordinate teacher requires at least two FIT rows")
    if coordinates.dtype not in (torch.float32, torch.float64):
        raise ValueError("FIT coordinates must use float32 or float64")
    if not bool(torch.isfinite(coordinates).all()):
        raise ValueError("FIT coordinates must be finite")
    centered = F.normalize(coordinates - coordinates.mean(1, keepdim=True), dim=1)
    logits = centered @ centered.T / temperature
    logits.fill_diagonal_(-1e9)
    top = torch.topk(logits, k=len(coordinates) - 1, dim=1)
    return torch.zeros_like(logits).scatter(1, top.indices, top.values.softmax(1))
