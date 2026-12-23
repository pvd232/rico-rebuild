"""Train a shared annotation encoder and optionally refresh graph donor weights."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .step_init import FIT, SPLITS, initialize, normalize

if TYPE_CHECKING:
    from rico.domain.mil.graph_neighborhoods import RegulatoryNeighborhoods
    from rico.domain.mil.inputs import ResponseEnvironment
    from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval
    from rico.domain.mil.tensors import GraphPack


def attach(
    model: nn.Module,
    target: Tensor,
    path: str,
    arm: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Keep the teacher fixed to its starting coordinates. Register student parameters only."""
    x, w = initialize(Path(path), target)
    model.register_buffer("step_x", x, persistent=False)
    model.register_parameter("step_weight", nn.Parameter(w))
    params = [cast(nn.Parameter, model.step_weight)]
    if arm != "learned":
        model.register_buffer(
            "step_target", normalize(target.detach().float()), persistent=False
        )
    if arm in ("proxy", "clean"):
        model.__dict__["dynamic_proxy"] = True
    if arm == "clean":
        model.register_parameter("step_head", nn.Parameter(w.new_zeros((128, 5000))))
        params.append(cast(nn.Parameter, model.step_head))
    if optimizer is not None:
        optimizer.add_param_group(dict(params=params, multiplier=1.0, weight_decay=0.0))


def identity(model: nn.Module) -> Tensor:
    """Apply one matrix to all perturbations. Only FIT contributes scaling statistics."""
    return normalize(cast(Tensor, model.step_x) @ cast(Tensor, model.step_weight))


def features(
    model: PriorWeightedDonorRetrieval, env: ResponseEnvironment, split: str
) -> Tensor:
    f = identity(model)
    if getattr(model, "dynamic_proxy", False):
        ep = env.episodes
        roots = torch.cat([ep.roots[k] for k in SPLITS])
        raw = f.new_zeros((ep.gene_count, 64)).index_copy(0, roots, f)
        support = raw[ep.roots["fit"]]
        unit = F.normalize(
            (raw - support.mean(0)) / support.std(0, unbiased=False).clamp_min(1e-6),
            dim=1,
        )
        sim = unit @ unit[ep.roots["fit"]].T
        if sim.requires_grad:
            sim.retain_grad()
        model.core.step_similarity = sim
    lo, hi = {"fit": (0, FIT), "tune": (FIT, 1785), "hold": (1785, 2057)}[split]
    return torch.cat((f[lo:hi], env.context["student_features"][split][:, 64:]), 1)


def reweight(
    ep: RegulatoryNeighborhoods,
    pack: GraphPack,
    roots: Tensor,
    hidden: Tensor | None,
    scores: Tensor,
    indices: Tensor,
) -> GraphPack:
    """Replace only missing gene seeds, preserving observed donors and regulatory regions.

    Mask hidden donors before top-17, then discard the query and keep 16.
    Membership is discrete. Gradients flow through the retained cosine scores.
    """
    gp = torch.nonzero(pack["nodes"] < ep.gene_count).flatten()
    genes = pack["nodes"][gp]
    query = ep.row[roots][pack["owner"][gp]]
    row = ep.row[genes]
    missing = (row < 0) | (row == query)
    if hidden is not None:
        missing |= hidden[row.clamp_min(0)]
    gp, genes, query = gp[missing], genes[missing], query[missing]
    candidates = indices[genes]
    order = torch.arange(17, device=roots.device).expand_as(candidates)
    sel = (
        order.masked_fill(candidates == query[:, None], 18)
        .topk(16, largest=False)
        .indices
    )
    donors = candidates.gather(1, sel)
    logits = scores[genes].gather(1, sel)
    assert_safe = torch.isfinite(logits).all() & (donors != query[:, None]).all()
    if hidden is not None:
        assert_safe &= ~hidden[donors].any()
    torch.ops.aten._assert_async.msg(assert_safe, "Ineligible graph donor")
    proxy = ((logits / 0.18).softmax(-1)[..., None] * ep.values[donors]).sum(1)
    updated = pack.copy()
    updated["seed"] = pack["seed"].index_copy(0, gp, proxy)
    return updated
