"""One GPU, sequential fits, strict parity against the same commit's full audit."""

import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .recipe import CHECKPOINTS, DEFAULT, LEVELS, rates, resolve, winner
from .render import sha

ROOT = Path.cwd()
CODE = Path(__file__).resolve().parent
COMMIT = os.environ["G_COMMIT"]
RUN = ROOT / "runs" / COMMIT


def read(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text())


def save(p: Path, data: object) -> None:
    tmp = p.with_suffix(".new")
    tmp.write_text(json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, p)


def rows(p: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in p.read_text().splitlines()]


def digest(v: object) -> str:
    return hashlib.sha256(
        json.dumps(v, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def require(ok: bool, reason: object) -> None:
    if not ok:
        raise ValueError(reason)


def verify(job: Path, trial: dict[str, Any], *, screen: bool = False) -> dict[str, Any]:
    seed = trial["seed"]
    stop = trial["stop"]
    level = trial["level"]
    c = trial["recipe"]
    d = job / f"b_{seed}"
    subprocess.run(["sha256sum", "-c", "receipt.sha", "--quiet"], cwd=d, check=True)
    tr = read(d / "training.json")
    spec = read(d / "spec.json")
    replay = read(d / "replay.json")
    require(
        spec["experiment"] == trial and spec["config"]["predictor_passes"] == 32, "spec"
    )
    require(
        tr["completed_passes"] == tr["selected_epoch"] == replay["epoch"] == stop,
        "stop",
    )
    require(
        not tr["HOLD_outcome_access"] and tr["deterministic_algorithms"], "protocol"
    )
    require(
        not replay["active"][0]
        and all(replay["active"][1:])
        and replay["unadjusted_tune_reproduced"],
        "replay",
    )
    require(
        len(tr["teacher_history"]) == 25 + stop and len(tr["history"]) == stop,
        "teacher",
    )
    steps = rows(d / "steps.jsonl")
    epochs = rows(d / "epochs.jsonl")
    require(
        len(steps) == 14 * stop and sum(t["n"] for t in steps) == 1703 * stop, "steps"
    )
    require([r["epoch"] for r in epochs] == list(range(1, stop + 1)), "epochs")
    checkpoints = {
        str(e): sha(d / f"model-{e}.pt")
        for e in sorted(set(CHECKPOINTS) | {stop})
        if e <= stop
    }
    require(sha(d / "model.pt") == checkpoints[str(stop)], "final checkpoint")
    captures = {}
    for i, t in enumerate(steps, 1):
        require(
            t["step"] == i
            and not t["branches"]
            and t["hidden_retrieval_max"] == 0
            and math.isfinite(t["total"]),
            i,
        )
        mult = tr["history"][(i - 1) // 14]["learning_rate_multiplier"]
        require(
            t["rate_by_role"] == {k: v * mult for k, v in rates(c).items()}, ("rate", i)
        )
        require(
            t["weighted"]["masked_proxy"]
            == t["losses"]["masked_proxy"] * c["proxy_weight"],
            ("proxy", i),
        )
        require(
            math.isclose(
                sum(t["weighted"].values()), t["total"], rel_tol=2e-6, abs_tol=1e-6
            ),
            ("loss", i),
        )
        if i in (1, 45, 112, 224, 336, 448):
            captures[str(i)] = {
                k: t[k] for k in ("gradient", "updated", "blocks", "delta")
            }
    for e, r in enumerate(tr["history"], 1):
        for name, v in r["losses"].items():
            # The trainer uses ordered +=. Python 3.12+ sum can round differently.
            total = 0.0
            for step in steps[(e - 1) * 14 : e * 14]:
                total += step["n"] * step["weighted"][name]
            mean = total / 1703
            require(v == mean, ("epoch loss", e, name, v, mean))
    pred = {}
    for e in range(1, stop + 1):
        with np.load(d / f"epoch{e}.npz") as f:
            for name in ("raw", "adjusted"):
                a = f[name]
                require(a.shape == (82, 5000) and bool(np.isfinite(a).all()), name)
                pred[f"{e}/{name}"] = hashlib.sha256(a.tobytes()).hexdigest()
    if stop >= 16 and seed == 123465 and c == DEFAULT:
        prior = read(CODE / "baseline/solo.json")["results"][0]
        require(
            pred["16/adjusted"] == prior["pred"]
            and checkpoints["16"] == prior["model"],
            "prior RTX mismatch",
        )
        require(
            [r["adjusted"] for r in epochs[:16]] == prior["epochs"],
            "prior RTX trajectory",
        )
    keys = [
        "step",
        "n",
        "rows",
        "hidden",
        "rng",
        "noise",
        "rng_end",
        "rate_by_role",
        "losses",
        "weighted",
        "total",
        "preclip",
        "clip",
    ]
    parity = dict(
        steps=digest([{k: t[k] for k in keys} for t in steps]),
        epochs=digest(epochs),
        init=sha(d / "init.json"),
        probes=digest(captures),
        weights=checkpoints,
        output=sha(d / "predictions.npz"),
        predictions=digest(pred),
        teacher=digest(tr["teacher_history"]),
        streams=digest([r["stream_sha256"] for r in tr["history"]]),
    )
    cache = (d / "cache-hit.json").exists()
    if screen and level == 5 and not cache:
        built = read(d / "cache-build.json")
        teacher = RUN / ("cache-" + job.name) / (built["key"] + ".pt")
        require(
            sha(teacher) == built["digest"] == teacher.with_suffix(".sha").read_text(),
            "cold teacher",
        )
    else:
        require(cache == (level == 5), "cache policy")
    return dict(
        parity=parity,
        final=epochs[-1]["adjusted"],
        candidate=winner(d) if stop == 32 else None,
        student_s=sum(t["seconds"] for t in steps),
        epoch_s=sum(r["pass_seconds"] for r in tr["history"]),
        steps=len(steps),
        audits=sum(t["blocks"] is not None for t in steps),
        graph_probes=sum("noisy1" in t for t in steps),
        cache_hit=cache,
        receipt=sha(d / "receipt.sha"),
        generated=digest(spec["patches"]),
        peak_allocated_gib=max(t["peak_gib"] for t in steps),
    )


def run(
    label: str,
    level: int,
    stop: int,
    c: dict[str, float],
    seed: int,
    ref: str,
    *,
    screen: bool = False,
) -> None:
    trial = dict(commit=COMMIT, recipe=resolve(c), level=level, stop=stop, seed=seed)
    job = RUN / label
    if (job / "pass.json").exists():
        require(read(job / "trial.json") == trial, "stale run")
        require(
            verify(job, trial, screen=screen) == read(job / "pass.json")["result"],
            "stored result",
        )
        return
    job.mkdir(parents=True)
    save(job / "trial.json", trial)
    (job / "env").symlink_to(ROOT / "env")
    env = dict(os.environ, G_ROOT=str(ROOT), G_TEACHERS=str(RUN / ("cache-" + ref)))
    if level == 0:
        env["G_EXPORT"] = "1"
    print(time.ctime(), "START", label, flush=True)
    with (job / "gpu.csv").open("w") as gpu, (job / "fit.log").open("w") as log:
        m = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,power.draw",
                "--format=csv,noheader,nounits",
                "-l",
                "1",
            ],
            stdout=gpu,
        )
        try:
            start = time.monotonic()
            subprocess.run(
                ["bash", str(CODE / "fit.sh"), str(seed)],
                cwd=job,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
            wall = time.monotonic() - start
        finally:
            m.terminate()
            m.wait()
    stats = list(csv.reader((job / "gpu.csv").read_text().splitlines()))
    save(job / "timing.json", dict(wall_s=wall))
    result = verify(job, trial, screen=screen)
    save(job / "observed.json", result)
    if label != ref:
        base = read(RUN / ref / "pass.json")["result"]
        for k, v in result["parity"].items():
            require(v == base["parity"][k], ("parity failure", label, k))
    summary = dict(
        trial=trial,
        result=result,
        reference=ref,
        wall_s=wall,
        peak_mib=max(int(x[1]) for x in stats),
        mean_gpu=statistics.mean(int(x[0]) for x in stats),
    )
    save(job / "pass.json", summary)
    print(time.ctime(), "PASS", label, wall, result["final"], flush=True)


def main() -> None:
    require(
        (ROOT / "inputs.checked").exists()
        and len(COMMIT) == 40
        and COMMIT == (CODE / "revision").read_text().strip(),
        "inputs",
    )
    require(
        sys.flags.optimize == 0 and "PYTHONOPTIMIZE" not in os.environ,
        "assertions required",
    )
    subprocess.run(["sha256sum", "-c", "bundle.sha", "--quiet"], check=True, cwd=CODE)
    # A second seed exercises every nondefault knob including k=64 and 40% masking.
    stress = {
        k: v[-1] if k not in ("projection_lr", "base_lr", "graph_lr") else v[0]
        for k, v in LEVELS.items()
    }
    for level in range(6):
        run(f"g{level}", level, 32, DEFAULT, 123465, "g0")
    for level in [0, 5]:
        run(f"stress{level}", level, 4, stress, 123469, "stress0")
    save(
        RUN / "complete.json",
        {p.parent.name: read(p) for p in sorted(RUN.glob("*/pass.json"))},
    )
    print("VERIFIED", COMMIT)


if __name__ == "__main__":
    main()
