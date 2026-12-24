"""FIT-only auxiliary gradients for measured donor alignment."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def donor_target(truth: Tensor, rows: Tensor, hidden: Tensor) -> Tensor:
    """Observed Pearson teacher over the same visible donor bank, without self."""
    if truth.ndim != 2 or hidden.shape != (len(truth),):
        raise ValueError("FIT truth or mask differs")
    normalized = F.normalize(
        truth.detach() - truth.detach().mean(1, keepdim=True), dim=1
    )
    score = normalized[rows] @ normalized.T / 0.2
    score = score.masked_fill(hidden[None], -torch.inf)
    score = score.scatter(1, rows[:, None], -torch.inf)
    return score.softmax(1)


def donor_alignment(weights: Tensor, target: Tensor) -> Tensor:
    """KL teacher to actual sharpened retrieval probabilities."""
    return (
        (target * (target.clamp_min(1e-30).log() - weights.clamp_min(1e-30).log()))
        .sum(1)
        .mean()
    )


def relation_parameters(core: nn.Module) -> tuple[tuple[nn.Parameter, bool], ...]:
    """Only region-to-gene operators and row 10 of their shared attention gates."""
    result = []
    for name, param in core.named_parameters():
        if name.startswith("layers.") and ".messages.region_to_gene." in name:
            result.append((param, False))
        elif name.startswith("layers.") and name.endswith(".gate"):
            result.append((param, True))
    if len(result) != 10 or sum(gate for _, gate in result) != 2:
        raise ValueError("Region-to-gene parameter inventory differs")
    return tuple(result)


def selected_gradients(
    loss: Tensor, parameters: Iterable[tuple[nn.Parameter, bool]]
) -> tuple[tuple[nn.Parameter, Tensor], ...]:
    """Get auxiliary gradients without modifying any other parameter gradient."""
    pairs = tuple(parameters)
    gradients = torch.autograd.grad(
        loss, [p for p, _ in pairs], retain_graph=True, allow_unused=True
    )
    result = []
    for (param, gate), grad in zip(pairs, gradients, strict=True):
        if grad is None:
            continue
        if gate:
            mask = torch.zeros_like(grad)
            mask[10] = grad[10]
            grad = mask
        result.append((param, grad))
    return tuple(result)


def add_gradients(gradients: Iterable[tuple[nn.Parameter, Tensor]]) -> None:
    """Add only these auxiliary gradients after the standard objective backward."""
    for param, grad in gradients:
        if param.grad is None:
            param.grad = grad
        else:
            param.grad.add_(grad)
