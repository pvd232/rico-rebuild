"""Helpers imported by the generated G trainer."""

import hashlib
import json
import os
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from .render import sha


class Digest(Protocol):
    def update(self, chunk: bytes, /) -> None: ...


class Groups(Protocol):
    param_groups: list[dict[str, Any]]


class Graph(Protocol):
    def graph_parameters(self) -> list[object]: ...


class Student(Protocol):
    core: Graph
    step_weight: object


class Plan(Protocol):
    seed: int


_draws: bytearray | None = None


def observe_draw(digest: Digest, chunk: bytes) -> None:
    digest.update(chunk)
    if _draws is not None:
        _draws.extend(chunk)


def group_rates(
    model: Student, opt: Groups, gain: Groups, peaks: dict[str, float], decay: float
) -> None:
    groups = opt.param_groups
    if len(groups) != 7 or len(gain.param_groups) != 1:
        raise ValueError("optimizer changed")
    names = (
        "student",
        "matrix",
        "temperature",
        "mechanism",
        "context",
        "ratio",
        "projection",
    )
    graph = {id(p) for p in model.core.graph_parameters()}
    ids = [id(p) for g in groups for p in g["params"]]
    new: list[dict[str, Any]] = []
    for name, g in zip(names, groups, strict=True):
        for role in (
            ("student", "graph")
            if name == "student"
            else ("projection", "head")
            if name == "projection"
            else (name,)
        ):
            params = []
            for p in g["params"]:
                if name == "student" and (role == "graph") != (id(p) in graph):
                    continue
                if name == "projection" and (role == "projection") != (
                    p is model.step_weight
                ):
                    continue
                params.append(p)
            if not params and role != "context":
                raise ValueError(role)
            new.append(
                dict(
                    g,
                    params=params,
                    study_role=role,
                    study_peak=peaks[role],
                    lr=peaks[role],
                    weight_decay=decay if name == "student" else g["weight_decay"],
                )
            )
    if sorted(ids) != sorted(id(p) for g in new for p in g["params"]) or len(
        ids
    ) != len(set(ids)):
        raise ValueError("parameter ownership")
    opt.param_groups[:] = new
    gain.param_groups[0]["study_role"] = "gain"


def cached_teacher(
    init: Callable[..., dict[str, Any]],
    data: object,
    state: object,
    pool: object,
    recipe: Plan,
    files: dict[str, Path],
    out: Path,
    level: int,
) -> dict[str, Any]:
    """Use a private, content-keyed initialization only. Refresh normally every epoch."""
    from importlib import import_module

    hooks = import_module("placement.hooks")
    global _draws
    root = Path(os.environ["G_TEACHERS"])
    root.mkdir(exist_ok=True)
    spec = json.loads((out / "spec.json").read_text())
    # Teacher sees the fixed SVD inputs, before the G projection is installed.
    key = dict(
        commit=os.environ.get("G_TEACHER_ORIGIN", os.environ["G_COMMIT"]),
        seed=recipe.seed,
        manifest=sha(files["manifest"]),
        prior=spec["prior"],
        recipe=spec["config"],
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        inputs={k: sha(files[k]) for k in ("response_data", "dependency", "cell_pool")}
        if level >= 5 or os.environ.get("G_EXPORT")
        else dict[str, str](),
    )
    stem = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    file = root / (stem + ".pt")
    receipt = file.with_suffix(".sha")
    if level >= 5 and receipt.exists():
        if sha(file) != receipt.read_text():
            raise ValueError("teacher digest mismatch")
        item = torch.load(file, weights_only=True)
        if item["key"] != key:
            raise ValueError("teacher inputs changed")
        hooks.draws.update(item["prefix"])
        if hooks.draws.hexdigest() != item["draw_digest"]:
            raise ValueError("teacher draws changed")
        torch.set_rng_state(item["cpu"])
        torch.cuda.set_rng_state(item["cuda"])
        random.setstate(item["random"])
        alg, keys, pos, gauss, cached = item["numpy"]
        np.random.set_state((alg, np.array(keys, dtype="uint32"), pos, gauss, cached))
        (out / "cache-hit.json").write_text(
            json.dumps(dict(key=stem, digest=receipt.read_text()))
        )
        return item["teacher"]
    export = level >= 5 or bool(os.environ.get("G_EXPORT"))
    _draws = bytearray() if export else None
    begin = time.monotonic()
    teacher = init(data, state, pool, recipe)
    elapsed = time.monotonic() - begin
    if export:
        prefix = bytes(_draws or b"")
        _draws = None
        alg, keys, pos, gauss, cached = np.random.get_state()
        # Save before any optimizer step can mutate the returned teacher state.
        safe = dict(teacher, pool_seen=torch.as_tensor(teacher["pool_seen"]).clone())
        payload = dict(
            key=key,
            teacher=safe,
            prefix=prefix,
            draw_digest=hooks.draws.hexdigest(),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            random=random.getstate(),
            numpy=(alg, keys.tolist(), pos, gauss, cached),
        )
        temp = root / f".{stem}.{os.getpid()}"
        torch.save(payload, temp)
        digest = sha(temp)
        if not receipt.exists():
            # Per-process caches on the single-worker benchmark. Never replace a published pair.
            os.link(temp, file)
            tmp_receipt = temp.with_suffix(".receipt-" + str(os.getpid()))
            tmp_receipt.write_text(digest)
            os.link(tmp_receipt, receipt)
            tmp_receipt.unlink()
        temp.unlink()
        (out / "cache-build.json").write_text(
            json.dumps(dict(key=stem, digest=digest, seconds=elapsed))
        )
    return teacher
