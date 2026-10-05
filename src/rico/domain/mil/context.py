"""Affine regulatory context for MIL gene states."""

import torch
from torch import nn
from torch.nn import functional as F


def configure_context(core, mode):
    if mode != "affine":
        raise ValueError("MIL requires affine regulatory context")
    for layer in core.layers:
        layer.ag_route = "explicit_context"
        layer.regulatory_share_logit.requires_grad_(False)
        layer.context_weight = nn.Parameter(layer.gate.new_zeros(64, 64))
        layer.context_shift = nn.Parameter(layer.gate.new_zeros(64, 64))


def gene_context(
    layer, target, message, present, established, regulatory, region_output, gene_target
):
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
