"""Affine regulatory context for MIL gene states."""

from __future__ import annotations

from typing import Protocol, cast

import torch
from torch import nn
from torch.nn import functional as F


class ContextLayer(Protocol):
    gate: nn.Parameter
    regulatory_share_logit: nn.Parameter
    self_projection: nn.Linear
    mix_logit: nn.Parameter
    context_weight: nn.Parameter
    context_shift: nn.Parameter


class ContextCore(Protocol):
    layers: nn.ModuleList


def configure_context(core: ContextCore, mode: str) -> None:
    if mode != "affine":
        raise ValueError("MIL requires affine regulatory context")
    for module in core.layers:
        layer = cast(ContextLayer, module)
        layer.regulatory_share_logit.requires_grad_(False)
        layer.context_weight = nn.Parameter(layer.gate.new_zeros(64, 64))
        layer.context_shift = nn.Parameter(layer.gate.new_zeros(64, 64))


def gene_context(
    layer: ContextLayer,
    target: torch.Tensor,
    message: torch.Tensor,
    present: torch.Tensor,
    established: torch.Tensor,
    regulatory: torch.Tensor,
    region_output: torch.Tensor,
    gene_target: torch.Tensor,
) -> torch.Tensor:
    own = layer.self_projection(target)
    existing = (established[..., None] * message[:, :8]).sum(1)
    blend = layer.mix_logit.sigmoid() * present[:, :8].any(1, keepdim=True)
    base = (1 - blend) * own + blend * existing
    context = (regulatory[..., None] * message[:, 8:]).sum(1)
    direction = F.normalize(context, dim=1, eps=1e-8)
    available = present[:, 8:].any(1, keepdim=True)
    scale = base.square().mean(1, keepdim=True).clamp_min(1e-12).sqrt()
    result = base * (1 + F.linear(direction, layer.context_weight) * available)
    result = result + scale * F.linear(direction, layer.context_shift) * available
    return torch.where(gene_target[:, None], result, region_output)
