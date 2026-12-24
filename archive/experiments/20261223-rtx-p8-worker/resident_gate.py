"""Batched CUDA process readout for the P7 cross/dropout factorial."""

import math
from itertools import accumulate

import torch
from torch import Tensor
from torch.nn import functional as F


def field_indices(sizes: tuple[int, ...], device: torch.device) -> tuple[Tensor, Tensor]:
    """Map each field's local positions to the flat process-group axis."""
    offset = torch.tensor([0, *accumulate(sizes[:-1])], device=device)
    position = torch.arange(max(sizes), device=device)
    valid = position < torch.tensor(sizes, device=device)[:, None]
    return (offset[:, None] + position).masked_fill(~valid, 0), valid


def fields(
    pooled: Tensor, weights: Tensor, basis: Tensor, indices: Tensor, valid: Tensor
) -> Tensor:
    """Project all six ragged fields using two batched matrix multiplications."""
    design = pooled[:, indices].permute(1, 0, 2).masked_fill(~valid[:, None, :], 0)
    design = F.normalize(design, dim=-1, eps=1e-8)
    loadings = weights[indices].masked_fill(~valid[:, :, None], 0)
    decoded = basis.unflatten(1, (len(indices), -1)).permute(1, 2, 0)
    return torch.bmm(torch.bmm(design, loadings), decoded).permute(1, 2, 0)


def training_fields(
    pooled: Tensor, weights: Tensor, basis: Tensor, sizes: tuple[int, ...],
) -> Tensor:
    """Use fixed field-wise CUDA GEMMs without padding the training gradients."""
    blocks = zip(
        pooled.split(sizes, 1), weights.split(sizes, 0), basis.chunk(len(sizes), 1),
        strict=True,
    )
    return torch.stack(
        [(F.normalize(x, dim=1, eps=1e-8) @ w) @ b.T for x, w, b in blocks], dim=-1,
    )


def gate(logits: Tensor, activity: Tensor, *, cross: bool, dropout_step: int | None) -> Tensor:
    """Apply the cross gate, then optionally mask it with the original dropout draw."""
    if not cross and dropout_step is None:
        return logits.sigmoid()
    features = activity.detach()
    active = features.abs().amax(1) > 0
    if cross:
        normalized = F.normalize(features.transpose(1, 2), dim=2, eps=1e-6)
        gram = torch.bmm(normalized, normalized.transpose(1, 2))
        attention = (2 * gram).masked_fill(~active[:, None, :], -1e9).softmax(2)
        centered = (logits - math.log(9.0)) * active
        logits = logits + torch.bmm(attention, centered.unsqueeze(2)).squeeze(2)
    value = logits.sigmoid()
    if dropout_step is None:
        return value
    rng = torch.Generator(device=value.device).manual_seed(800000 + dropout_step)
    draw = torch.rand(value.shape, device=value.device, generator=rng)
    keep = (draw >= 0.1) & active
    best = draw.masked_fill(~active, -1).argmax(1, keepdim=True)
    fallback = torch.zeros_like(keep).scatter(1, best, True) & active
    keep = keep | (~keep.any(1, keepdim=True) & fallback)
    count = active.sum(1, keepdim=True).clamp_min(1)
    return value * keep / (0.9 + 0.1**count / count)
