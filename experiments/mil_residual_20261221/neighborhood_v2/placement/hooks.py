"""Add v2 instrumentation and one bounded auxiliary to the archived student step."""

import hashlib
import json
import os
import time
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor

from .continuous import apply
from .contracts import Environment, Student
from .neighbors import (
    audit,
    block,
    budget,
    gradients,
    objective,
    post,
    sha,
    targets,
    unit_rows,
)
from .visible import visible_loss

out = Path(os.environ["V2_OUT"])
arm = os.environ["V2_ARM"]
visible = os.environ.get("V2_BUDGET") == "visible"
assert arm in ("U", "B", "C", "D")
record: dict[str, Any] = {}
target: tuple[Tensor, Tensor, int]
probes: list[Tensor] = []
draws = hashlib.sha256()
capture = False


def write(name: str, d: dict[str, Any]) -> None:
    with (out / name).open("a") as f:
        print(json.dumps(d, allow_nan=False), file=f)


def initialize(
    model: Student,
    opt: torch.optim.Optimizer,
    gain: torch.optim.Optimizer,
    env: Environment,
) -> None:
    global target
    assert not model.core.active[0] and all(model.core.active[1:])
    assert not model.core.graph_input.weight.count_nonzero()
    names = {id(p): k for k, p in model.named_parameters() if p.requires_grad}
    groups = [
        [names[id(p)] for p in g["params"]] for o in (opt, gain) for g in o.param_groups
    ]
    assert sorted(sum(groups, [])) == sorted(names.values())
    target = targets(env.targets["fit"])
    assert not target[2]
    torch.save(model.state_dict(), out / "initial.pt")
    torch.save(target, out / "target.pt")
    write(
        "init.json",
        dict(
            owners=groups,
            initial={k: sha(t) for k, t in model.state_dict().items()},
            ids=sha(target[0]),
            probabilities=sha(target[1]),
            ties=target[2],
            keys=sha(env.keys),
            draws=draws.hexdigest(),
        ),
    )


def begin(epoch: int, batch: int, rows: Tensor, hidden: Tensor) -> None:
    global capture
    assert hidden[rows].all() and int(hidden.sum()) == 341
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    probes.clear()
    record.clear()
    capture = batch in (1, 14) or (epoch, batch) == (4, 3)
    record.update(
        step=14 * (epoch - 1) + batch,
        start=time.monotonic(),
        n=len(rows),
        rows=sha(rows),
        hidden=sha(hidden),
        rng=sha(torch.cuda.get_rng_state()),
    )


@torch.no_grad()
def relations(
    edge: dict[str, Tensor],
    message: Tensor,
    weights: Tensor,
    alpha: Tensor,
    active: list[bool] | None,
) -> None:
    if not capture:
        return
    relation = edge["relation"]
    count = torch.zeros(12, device=message.device).index_add_(
        0, relation, torch.ones_like(relation, dtype=message.dtype)
    )
    entropy = -(alpha * alpha.clamp_min(1e-30).log()).mean(1)
    ent = torch.zeros_like(count).index_add_(0, relation, entropy)
    valid = message.new_tensor(active if active is not None else [True] * 12)
    probes.append(
        torch.stack(
            [
                count * valid,
                ent * valid,
                message.square().sum((0, 2)) * valid,
                weights.sum(0),
                torch.full_like(count, len(message)),
            ]
        )
    )


def measure(tag: str) -> None:
    if probes:
        for i in (0, 1):
            count, ent, ss, mass, num = torch.stack(probes[i::2]).sum(0)
            record[tag + str(i + 1)] = dict(
                edges=count.tolist(),
                entropy=(ent / num).tolist(),
                message_rms=(ss / (64 * num)).sqrt().tolist(),
                gate=(mass / num).tolist(),
            )
        probes.clear()


def losses(
    model: Student, env: Environment, rows: Tensor, hidden: Tensor
) -> dict[str, Any]:
    terms = {}
    if arm in ("B", "D"):
        terms["pre"] = objective(model.step_x[:1703] @ model.step_weight, rows, target)[
            0
        ]
    if arm in ("C", "D"):
        if visible:
            terms["post"] = visible_loss(model, env, rows, hidden, target, record)
        else:
            z = post(model, env, hidden)
            terms["post"] = objective(z, rows, target)[0]
        measure("masked_post")
    return terms


def augment(
    model: Student,
    env: Environment,
    rows: Tensor,
    hidden: Tensor,
    parts: dict[str, Any],
    total: Tensor,
    opt: torch.optim.Optimizer,
    gain: torch.optim.Optimizer,
) -> tuple[Any, ...]:
    global capture
    step = record["step"]
    measure("base")
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    monitored = {k: p for k, p in params.items() if block(k) != "base"}
    raw = {k: float(v.detach()) for k, v in parts.items()}
    factor = dict(
        coefficient=0.1,
        gene_correlation=0.2,
        metric_regularization=0.1,
        reconstruction=0.1,
        masked_proxy=0.1,
    )
    record.update(
        losses={k: v / factor.get(k, 1.0) for k, v in raw.items()},
        weighted={**raw, "masked_proxy": 0.1 * raw["masked_proxy"]},
        lr=[g["lr"] for o in (opt, gain) for g in o.param_groups],
    )
    objectives: dict[str, Tensor] = (
        losses(model, env, rows, hidden) if step >= 45 else {}
    )
    capture = False
    ref = parts["coefficient"] + parts["gene_correlation"]
    grads = {k: gradients(v, monitored) for k, v in dict(ref=ref, **objectives).items()}
    stats = audit(list(monitored), grads)
    record.update(blocks=stats, branches={}, roots=1703 if "post" in objectives else 0)
    if os.environ.get("V2_BUDGET") in ("continuous", "visible") and objectives:
        if (
            arm != "C"
            or set(objectives) != {"post"}
            or len(stats) != (13 if visible else 12)
        ):
            raise ValueError(
                "continuous routing is restricted to the specified C pilot"
            )
        if visible:
            record["roots"] = len(rows)
            assert stats["head"]["post"] > 0
        offer = budget(stats, "post", 1.0, step)["before"]
        total.backward()
        decision = apply(monitored, grads, stats, offer)
        record["branches"]["post"] = decision
        record["losses"]["post"] = float(objectives["post"].detach())
        record.update(
            total=float(total.detach()), rng_end=sha(torch.cuda.get_rng_state())
        )
        return None, {k: p.detach().clone() for k, p in params.items()}
    for tag, value in objectives.items():
        decision = budget(stats, tag, 1 / len(objectives), step)
        record["branches"][tag] = decision
        c = decision["weight"]
        record["losses"][tag] = float(value.detach())
        record["weighted"][tag] = c * record["losses"][tag]
        if c:
            total = total + c * value
    for b, d in stats.items():
        used = sum(
            d.get(tag, 0) * decision["weight"]
            for tag, decision in record["branches"].items()
        )
        assert used <= 0.250001 * d.get("ref", 0), b
    record.update(total=float(total.detach()), rng_end=sha(torch.cuda.get_rng_state()))
    return total, {k: p.detach().clone() for k, p in params.items()}


@torch.no_grad()
def digest_params(model: Student, gradient: bool) -> str:
    h = hashlib.sha256()
    for k, p in model.named_parameters():
        v = p.grad if gradient else p
        h.update((k + "=" + ("none" if v is None else sha(v))).encode())
    return h.hexdigest()


@torch.no_grad()
def finish(model: Student, before: dict[str, Any], norm: Tensor) -> None:
    deltas: dict[str, list[Tensor]] = {}
    for k, p in model.named_parameters():
        if k in before:
            group = block(k)
            if group == "head" and record["step"] <= 44:
                group = "base"
            deltas.setdefault(group, []).append((p - before[k]).square().sum())
    if record["step"] == 1 or (
        os.environ.get("V2_BUDGET") in ("continuous", "visible")
        and record["step"] in (44, 45, 70, 224)
    ):
        record.update(
            updated=digest_params(model, False), gradient=digest_params(model, True)
        )
    if record["step"] == 45:
        assert (
            all(
                record["blocks"][k].get("post", 0) > 0
                for k in [
                    "W",
                    "graph_input",
                    "layers.0",
                    "layers.1",
                    "body",
                    "query_projection",
                ]
            )
            if arm in ("C", "D")
            else True
        )
    record["delta"] = {k: float(torch.stack(v).sum().sqrt()) for k, v in deltas.items()}
    record.update(
        preclip=float(norm),
        clip=min(1.0, 5 / (float(norm) + 1e-6)),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    record["seconds"] = time.monotonic() - record.pop("start")
    write("steps.jsonl", record)


@torch.no_grad()
def infer(model: Student, env: Environment, split: str) -> tuple[Any, ...]:
    adjust = import_module("arm.weights").adjust

    inference = import_module("rico.domain.mil.inference")

    direct = torch.tensor(
        np.load(Path(os.environ["J"]) / "arm/noise.npz")["weight"], device="cuda"
    )
    effective = []
    recover = inference.recover

    def capture_recover(base: Tensor, w: Tensor, bank: Tensor) -> Tensor:
        adj = adjust(w, direct, "reliability")
        effective.append(
            torch.stack(
                [w.square().sum(1).reciprocal(), adj.square().sum(1).reciprocal()], 1
            )
        )
        return recover(base, adj, bank)

    with patch.object(inference, "recover", capture_recover):
        y = inference.predict_split(model, env, split)
    return y, torch.cat(effective)


def pearson(y: Tensor, t: Tensor) -> float:
    a, b = y.double(), t.double()
    return float(
        torch.cosine_similarity(a - a.mean(1, True), b - b.mean(1, True), dim=1).mean()
    )


@torch.no_grad()
def geometry(model: Student, env: Environment) -> dict[str, Any]:
    features = import_module("arm.raw_fit").features

    z = model.query(features(model, env, "fit"), env.context["graph"]["fit"])
    unit = unit_rows(z)
    n = len(z)
    singular = torch.linalg.svdvals(unit).double()
    p = singular / singular.sum()
    loss = hits = 0.0
    for rows in torch.arange(n, device=z.device).split(128):
        ce, logits = objective(z, rows, target)
        loss += float(ce) * len(rows)
        hits += float(
            (logits.topk(16, 1).indices[:, :, None] == target[0][rows, None, :])
            .any(2)
            .float()
            .sum()
        )
    return dict(
        ce=loss / n,
        overlap=hits / (16 * n),
        rank=float((-(p * p.clamp_min(1e-30).log()).sum()).exp()),
        cos=float((z.sum(0).square().sum() - z.square().sum()) / (n * (n - 1))),
    )


@torch.no_grad()
def evaluate(model: Student, env: Environment, epoch: int, prediction: Tensor) -> None:
    y, eff = infer(model, env, "tune")
    truth = env.targets["tune"]
    meta = dict(
        epoch=epoch,
        keys=sha(env.keys),
        draws=draws.hexdigest(),
        raw=pearson(prediction, truth),
        adjusted=pearson(y, truth),
        donors=eff.mean(0).tolist(),
        unmasked=geometry(model, env),
    )
    arrays = dict(
        raw=prediction.cpu().numpy(),
        adjusted=y.cpu().numpy(),
        effective=eff.cpu().numpy(),
    )
    if epoch in (4, 8, 16):
        w = model.core.graph_input.weight
        old = w.clone()
        try:
            w.zero_()
            zero, _ = infer(model, env, "tune")
            meta.update(
                zero_graph=geometry(model, env), zero_adjusted=pearson(zero, truth)
            )
            arrays["zero"] = zero.cpu().numpy()
        finally:
            w.copy_(old)
    np.savez(out / f"epoch{epoch}.npz", **arrays)
    write("epochs.jsonl", meta)
