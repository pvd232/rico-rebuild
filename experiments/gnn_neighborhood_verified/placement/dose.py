"""Measure active versus available gradients and the actual AdamW response."""

import copy
from typing import Any

import torch
from torch import Tensor

from .neighbors import block


@torch.no_grad()
def dose(
    stats: dict[str, Any],
    branches: dict[str, Any],
    grads: dict[str, Any],
    *,
    uncapped: bool = False,
) -> dict[str, Any]:
    rows = {}
    for name, d in stats.items():
        norms = {tag: h["weight"] * d.get(tag, 0.0) for tag, h in branches.items()}
        parts = []
        for key in grads["ref"]:
            if block(key) != name:
                continue
            terms = [
                grads[tag][key] * h["weight"]
                for tag, h in branches.items()
                if grads[tag][key] is not None and h["weight"]
            ]
            if terms:
                parts.append(torch.stack(terms).sum(0).square().sum())
        net = float(torch.stack(parts).sum().sqrt()) if parts else 0.0
        ref = d.get("ref", 0.0)
        gross = sum(norms.values())
        if net > gross * 1.00001 + 1e-12 or (not uncapped and gross > 0.250001 * ref):
            raise ArithmeticError(name)
        rows[name] = dict(
            reference=ref, net=net, gross=gross, weighted=norms, undefined=ref == 0
        )
    for tag, h in branches.items():
        if uncapped:
            h["limiting"] = "fixed"
            continue
        limits = {
            name: d.get("ref", 0.0) / (4 * (d[tag] + 1e-12))
            for name, d in stats.items()
            if d.get(tag, 0) > 0
        }
        h["limiting"] = min(
            {**limits, "ceiling": 1.0}, key=lambda name: limits.get(name, 1.0)
        )
    return rows


def shadow(
    base: Tensor, params: dict[str, Any], opt: torch.optim.Optimizer
) -> dict[str, Tensor]:
    """Copy parameters and optimizer in one deepcopy to preserve group aliases."""
    rng = torch.cuda.get_rng_state()
    grads = torch.autograd.grad(
        base, tuple(params.values()), allow_unused=True, retain_graph=True
    )
    cloned, optimizer = copy.deepcopy((params, opt))
    for p, g in zip(cloned.values(), grads, strict=True):
        p.grad = None if g is None else g.detach().clone()
    torch.nn.utils.clip_grad_norm_(list(cloned.values()), 5.0, error_if_nonfinite=True)
    optimizer.step()
    if not torch.equal(rng, torch.cuda.get_rng_state()):
        raise RuntimeError("shadow consumed RNG")
    return {k: p.detach() for k, p in cloned.items()}


@torch.no_grad()
def distance(base: dict[str, Tensor], active: dict[str, Any]) -> dict[str, float]:
    terms = {}
    for name, p in base.items():
        terms.setdefault(block(name), []).append((active[name] - p).square().sum())
    return {key: float(torch.stack(v).sum().sqrt()) for key, v in terms.items()}
