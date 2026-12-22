"""Add v2 instrumentation and one bounded auxiliary to the archived student step."""

import hashlib
import json
import math
import os
import time
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor

from .contracts import Environment, Student
from .dose import distance, dose, shadow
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
from .trace import trace

out = Path(os.environ["V2_OUT"])
arm = os.environ["V2_ARM"]
assert arm in ("U", "B", "C", "D", "E", "F", "G", "H")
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
    if arm == "G":
        from .response_init import install

        install(
            model.step_x[:1703],
            env.targets["fit"],
            model.step_weight,
            model.inactive_rows,
        )
    if arm == "H":
        from .family_init import install as install_family

        src = Path(os.environ["J"]) / "work/sensitivity/independent/dependency.pt"
        memory = torch.load(src, weights_only=True, map_location="cpu")["memory"]
        install_family(
            model.step_x[:1703], memory, model.step_weight, model.inactive_rows
        )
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


def retrieval_ce(
    model: Student, env: Environment, rows: Tensor, hidden: Tensor
) -> Tensor:
    """Score outcome-masked queries against all nonself FIT keys, without donor values."""
    inference = import_module("rico.domain.mil.inference")
    retrieve = import_module(
        "rico.domain.mil.retrieval"
    ).PriorWeightedDonorRetrieval.retrieve
    assert inference.TEMPERATURE_MULTIPLIER == 0.975
    fit = inference.steps.features(model, env, "fit")
    ep = env.episodes
    graph = inference.prepare(ep, ep.roots["fit"][rows], hidden)
    assert graph["hidden"] is hidden and hidden[rows].all() and "packs" not in graph
    x = fit[rows]
    query = model.query(x, graph)
    # Use predict_split's temperature, preserving the live parameter and its gradient.
    log_t = model.log_temperature + math.log(inference.TEMPERATURE_MULTIPLIER)
    scorer = SimpleNamespace(embed=model.embed, log_temperature=log_t)
    keys = env.keys.detach()
    _, q = retrieve(scorer, query, x, fit, keys, keys.new_zeros((len(keys), 1)), rows)
    ids, p, _ = target
    support = q.gather(1, ids[rows])
    assert q.shape == (len(rows), 1703) and support.shape == (len(rows), 96)
    assert not q.gather(1, rows[:, None]).count_nonzero() and (support > 0).all()
    if record["step"] == 45:
        with torch.no_grad():
            logits = model.embed(query, x) @ model.embed(keys, fit).T / log_t.exp()
            expected = logits.scatter(1, rows[:, None], -torch.inf).softmax(1)
            torch.testing.assert_close(q, expected, atol=0, rtol=0)
            record["score_parity"] = True
    record["fit_mass96"] = float(support.detach().sum(1).mean())
    record["temperature"] = float(log_t.detach().exp())
    return -(p[rows].detach() * support.log()).sum(1).mean()


def losses(
    model: Student, env: Environment, rows: Tensor, hidden: Tensor
) -> dict[str, Any]:
    terms = {}
    if arm in ("B", "D"):
        terms["pre"] = objective(model.step_x[:1703] @ model.step_weight, rows, target)[
            0
        ]
    if arm in ("C", "D"):
        z = post(model, env, hidden)
        terms["post"] = objective(z, rows, target)[0]
        measure("masked_post")
    if arm in ("E", "F"):
        terms["retrieval"] = retrieval_ce(model, env, rows, hidden)
        measure("masked_retrieval")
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
    if "retrieval" in objectives:
        head = {
            k: params[k]
            for k in ("matrix", "log_temperature", "log_family_interaction_ratio")
        }
        reach = gradients(objectives["retrieval"], head)
        record["head_norms"] = {k: float(v.norm()) for k, v in reach.items()}
    base = total
    ref = parts["coefficient"] + parts["gene_correlation"]
    grads = {k: gradients(v, monitored) for k, v in dict(ref=ref, **objectives).items()}
    stats = audit(list(monitored), grads)
    record.update(
        blocks=stats,
        branches={},
        roots=1703
        if "post" in objectives
        else len(rows)
        if "retrieval" in objectives
        else 0,
    )
    for tag, value in objectives.items():
        decision = budget(stats, tag, 1 / len(objectives), step, uncapped=arm == "F")
        record["branches"][tag] = decision
        c = decision["weight"]
        record["losses"][tag] = float(value.detach())
        record["weighted"][tag] = c * record["losses"][tag]
        if c != decision["before"]:
            raise ValueError("coefficient intervention")
        if c:
            total = total + c * value
    for b, d in stats.items():
        used = sum(
            d.get(tag, 0) * decision["weight"]
            for tag, decision in record["branches"].items()
        )
        if arm != "F":
            assert used <= 0.250001 * d.get("ref", 0), b
    if objectives:
        record["dose"] = dose(stats, record["branches"], grads, uncapped=arm == "F")
        if step in (58, 224):
            record["_shadow"] = shadow(base, params, opt)
    record.update(
        base_loss=float(base.detach()),
        total=float(total.detach()),
        rng_end=sha(torch.cuda.get_rng_state()),
    )
    return total, {k: p.detach().clone() for k, p in params.items()}


@torch.no_grad()
def compare_step(model: Student) -> None:
    if "_shadow" in record:
        record["base_active_distance_preconstraint"] = distance(
            record.pop("_shadow"), dict(model.named_parameters())
        )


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
            deltas.setdefault(block(k), []).append((p - before[k]).square().sum())
    if record["step"] == 1:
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
        inference = import_module("rico.domain.mil.inference")
        adjust = import_module("arm.weights").adjust
        direct = torch.tensor(
            np.load(Path(os.environ["J"]) / "arm/noise.npz")["weight"], device="cuda"
        )
        probes = trace(model, env, inference, adjust, direct, prediction)
        arrays.update({k: t.cpu().numpy() for k, t in probes.items()})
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
