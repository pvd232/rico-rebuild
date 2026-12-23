import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

base = Path.cwd()


def read(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def sha(f: str | Path) -> str:
    with open(f, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def emit(path: Path | str, data: object) -> None:
    p = Path(path)
    tmp = p.with_suffix(".new")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2))
    os.replace(tmp, p)


def log(event: object) -> None:
    print(stamp(), event, flush=True)


seed = 123465
assert Path("inputs.checked").exists()
assert Path(sys.executable).parent == base / "env/bin"
expected = read("expected-tune.json")["runs"]["G123465"]
assert expected["files"]["epoch16.npz"] == sha("archive16.npz")
spec = read("expected-spec.json")
assert sha("expected-spec.json") == expected["files"]["spec.json"]
assert sha("expected-init.json") == expected["files"]["init.json"]


def prepare(n: int, i: int) -> Path:
    d = base / f"c{n}" / f"w{i}"
    d.mkdir(parents=True)
    for name in [
        "env",
        "py",
        "common",
        "string",
        "corrected",
        "placement",
        "env.sh",
        "fit.sh",
        "inputs.checked",
    ]:
        (d / name).symlink_to(base / name)
    return d


def fit(d: Path, gate: threading.Barrier) -> tuple[int, float, float]:
    with open(d / "fit.log", "w") as f:
        gate.wait()
        start = time.monotonic()
        log(f"start {d.relative_to(base)}")
        proc = subprocess.Popen(
            ["bash", "fit.sh", "G", str(seed)],
            cwd=d,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        (d / "fit.pid").write_text(str(proc.pid))
        status = proc.wait()
        end = time.monotonic()
        emit(
            d / "finish.json",
            dict(status=status, sec=end - start, start=start, end=end, utc=stamp()),
        )
        log(f"end {d.relative_to(base)} status={status} sec={end - start:.3f}")
        return status, start, end


def verify(d: Path) -> dict[str, Any]:
    root = d / "fit_G" / "b_123465"
    subprocess.run(["sha256sum", "-c", "receipt.sha", "--quiet"], check=True, cwd=root)
    steps = [
        json.loads(line) for line in (root / "steps.jsonl").read_text().splitlines()
    ]
    epochs = [
        json.loads(line) for line in (root / "epochs.jsonl").read_text().splitlines()
    ]
    training = read(root / "training.json")
    meta = read(root / "spec.json")
    replay = read(root / "replay.json")
    assert all(
        meta[k] == spec[k]
        for k in [
            "seed",
            "config",
            "patches",
            "identity_width",
            "driver",
            "prior",
            "arm",
            "factor",
        ]
    )
    assert (
        training["selected_epoch"] == training["completed_passes"] == 16
        and len(epochs) == 16
    )
    assert len(steps) == 224 and all(
        r["step"] == idx
        and r["hidden_retrieval_max"] == 0
        and not r["branches"]
        and np.isfinite(r["total"])
        for idx, r in enumerate(steps, 1)
    )
    assert (
        replay["seed"] == seed
        and replay["epoch"] == 16
        and replay["unadjusted_tune_reproduced"]
    )
    assert not replay["active"][0] and all(replay["active"][1:])
    assert sum(row["n"] for row in steps) == 1703 * 16
    assert [r["epoch"] for r in epochs] == list(range(1, 17))
    init = read(root / "init.json")["initial"]["step_weight"]
    x = epochs[-1]["adjusted"]
    assert np.isfinite(x)
    with np.load(root / "epoch16.npz") as z:
        a = z["adjusted"]
        assert a.shape == (82, 5000) and np.isfinite(a).all()
        ph = hashlib.sha256(a.tobytes()).hexdigest()
        with np.load("archive16.npz") as ar:
            b = ar["adjusted"]
            delta = a.astype("float64") - b
    res = dict(
        worker=str(d.relative_to(base)),
        final_tune=x,
        vs_l4=x - expected["adjusted"],
        max_abs_l4=float(abs(delta).max()),
        rmse_l4=float((delta**2).mean() ** 0.5),
        initial=init,
        init_match=init == read("expected-init.json")["initial"]["step_weight"],
        pred=ph,
        model=sha(root / "model.pt"),
        training_seconds=sum(r["pass_seconds"] for r in training["history"]),
        student_seconds=sum(r["seconds"] for r in steps),
        p50_step=statistics.median(r["seconds"] for r in steps),
        peak_allocated_gib=max(r["peak_gib"] for r in steps),
        epochs=[r["adjusted"] for r in epochs],
        trace=hashlib.sha256(
            json.dumps(
                [
                    [r[k] for k in ["rows", "hidden", "noise", "rng", "rng_end", "lr"]]
                    for r in steps
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        checksums=sha(root / "receipt.sha"),
        wall_seconds=read(d / "finish.json")["sec"],
    )
    emit(d / "verified.json", res)
    return res


def run(n: int) -> None:
    ds = [prepare(n, i) for i in range(1, n + 1)]
    gate = threading.Barrier(n)
    fields = "timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm"
    with open(f"c{n}/gpu.csv", "w") as out:
        mon = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=" + fields,
                "--format=csv,noheader,nounits",
                "-l",
                "1",
            ],
            stdout=out,
        )
        try:
            with ThreadPoolExecutor(max_workers=n) as executor:
                times = list(executor.map(fit, ds, [gate] * n))
        finally:
            mon.terminate()
            mon.wait()
    if any(x[0] for x in times):
        raise RuntimeError(times)
    elapsed = max(t[2] for t in times) - min(t[1] for t in times)
    results = [verify(d) for d in ds]
    anchor = read("c1/w1/verified.json")
    for r in results:
        r["matches_solo"] = all(
            r[k] == anchor[k] for k in ["pred", "initial", "trace", "epochs"]
        )
        r["model_matches_solo"] = r["model"] == anchor["model"]
    stats = list(csv.reader(open(f"c{n}/gpu.csv")))

    def column(i: int) -> list[float]:
        return [
            float(row[i])
            for row in stats
            if len(row) == 9 and row[i].strip().replace(".", "", 1).isdigit()
        ]

    summary = dict(
        n=n,
        elapsed_s=elapsed,
        starts_spread=max(x[1] for x in times) - min(x[1] for x in times),
        fits_per_hour=n * 3600 / elapsed,
        mean_gpu=statistics.mean(column(2)),
        max_mem_mib=max(column(4)),
        capacity_mib=max(column(5)),
        samples=len(stats),
        end=stamp(),
        results=results,
    )
    emit(f"c{n}/summary.json", summary)
    log({k: v for k, v in summary.items() if k != "results"})
    log([(r["final_tune"], r["matches_solo"], r["init_match"]) for r in results])


for n in range(1, 5):
    if Path(f"c{n}/summary.json").exists():
        continue
    run(n)
Path("DONE").write_text(stamp())
log("DONE")
