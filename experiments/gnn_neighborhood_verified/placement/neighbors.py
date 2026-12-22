"""Student-to-student supervision over a common, outcome-masked FIT bank."""

import hashlib
from importlib import import_module
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .contracts import Environment, Student


def sha(t: Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
def targets(y: Tensor) -> tuple[Tensor, Tensor, int]:
    unit = F.normalize(y.float(), dim=1)
    cos = (unit @ unit.T).fill_diagonal_(-1e9)
    vals, ids = cos.topk(96, 1)
    boundary = cos.topk(97, 1).values
    assert not (ids == torch.arange(len(y), device=y.device)[:, None]).any()
    return ids, (vals / 0.2).softmax(1), int((boundary[:, 95] == boundary[:, 96]).sum())


def unit_rows(z: Tensor) -> Tensor:
    return F.normalize(
        (z - z.mean(0)) / z.std(0, unbiased=False).clamp_min(1e-6), dim=1
    )


def objective(
    z: Tensor, rows: Tensor, target: tuple[Tensor, Tensor, int]
) -> tuple[Tensor, Tensor]:
    ids, p, _ = target
    v = unit_rows(z)
    logits = (v[rows] @ v.T / 0.1).scatter(1, rows[:, None], -torch.inf)
    return -(p[rows] * logits.log_softmax(1).gather(1, ids[rows])).sum(1).mean(), logits


def post(model: Student, env: Environment, hidden: Tensor) -> Tensor:
    features = import_module("arm.raw_fit").features

    prepare = import_module("rico.domain.mil.inference").prepare

    ep = env.episodes
    assert ep is model.core.episode
    assert hidden.shape == (1703,) and int(hidden.sum()) == 341
    graph = prepare(ep, ep.roots["fit"], hidden)
    assert "packs" not in graph and graph["hidden"] is hidden
    previous = model.core.checkpoint_graph
    try:
        model.core.checkpoint_graph = True
        z = model.query(features(model, env, "fit"), graph)
    finally:
        model.core.checkpoint_graph = previous
    assert z.shape == (1703, 128)
    return z


def block(k: str) -> str:
    if k == "step_weight":
        return "W"
    if k.startswith("core.student."):
        return k.split(".")[2]
    if k.endswith((".context_weight", ".context_shift")):
        return "context." + k.split(".")[2]
    if k.startswith("core.layers."):
        return ".".join(k.split(".")[1:3])
    if k.startswith("core."):
        return k.split(".")[1]
    return "base"


def gradients(loss: Tensor, params: dict[str, Any]) -> dict[str, Any]:
    grads = torch.autograd.grad(
        loss, tuple(params.values()), retain_graph=True, allow_unused=True
    )
    return dict(zip(params, grads, strict=True))


def audit(names: list[str], grads: dict[str, Any]) -> dict[str, Any]:
    # Structural reach and norms are distinct. Accumulate moments on device.
    grouped = {}
    for k in names:
        grouped.setdefault(block(k), []).append(k)
    result = {}
    for group, keys in grouped.items():
        pieces = {}
        counts = {}
        for tag, g in grads.items():
            used = [g[k] for k in keys if g[k] is not None]
            counts[tag] = len(used)
            if used:
                pieces[tag] = torch.cat(
                    [
                        (
                            g[k]
                            if g[k] is not None
                            else torch.zeros_like(
                                next(
                                    gg[k] for gg in grads.values() if gg[k] is not None
                                )
                            )
                        ).reshape(-1)
                        for k in keys
                        if any(gg[k] is not None for gg in grads.values())
                    ]
                )
        report = {tag: v.norm() for tag, v in pieces.items()}
        for i, (tag, x) in enumerate(pieces.items()):
            for other, y in list(pieces.items())[:i]:
                report[other + "_" + tag] = torch.dot(x, y) / (
                    report[tag] * report[other]
                ).clamp_min(1e-30)
        values = torch.stack(list(report.values())).tolist() if report else []
        result[group] = dict(reached=counts, **dict(zip(report, values, strict=True)))
    return result


def budget(
    stats: dict[str, Any], tag: str, share: float, step: int, *, uncapped: bool = False
) -> dict[str, Any]:
    import math

    limit = share
    conflicts = []
    seen = False
    for name, d in stats.items():
        a = d.get(tag, 0.0)
        r = d.get("ref", 0.0)
        if (
            not math.isfinite(a + r)
            or min(a, r) < 0
            or not math.isfinite(d.get("ref_" + tag, 0.0))
        ):
            raise ArithmeticError(name)
        if a == 0:
            continue
        seen = True
        if min(a, r) > 1e-12 and d["ref_" + tag] < -0.5:
            conflicts.append(name)
        if not uncapped:
            limit = min(limit, 0.25 * share * r / (a + 1e-12))
    if uncapped:
        assert tag == "retrieval" and share == 1.0
        # Fixed scale from E's FIT gradient norms, independent of batch conflicts.
        limit = 0.01
    if not seen:
        raise RuntimeError("no gradient for " + tag)
    before = limit * min(1.0, max(0.0, (step - 44) / 14))
    return dict(before=before, weight=before, conflicts=conflicts)
