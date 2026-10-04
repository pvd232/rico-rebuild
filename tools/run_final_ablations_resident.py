"""Resident orchestration of the unchanged, hash-bound final-ablation trainer."""
import argparse
import gc
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

EXPECTED_CODE_HASH = "0cf66c99e5da66d881ca81b6fd1da5e70afef05254458b1ebb0c9ed4dacc5646"
STAGE_SECONDS = 90


def emit(kind, **fields):
    print("RESIDENT_" + kind + " " + json.dumps(fields, sort_keys=True), flush=True)


def progress(folder, arms):
    rows = []
    for arm in arms:
        path = folder / arm / "training.json"
        if path.exists():
            r = json.loads(path.read_text())
            rows.append(dict(arm=arm, epoch=r["epoch"],
                             training_seconds=sum(h["training_seconds"] for h in r["history"])))
    return rows


def worker(a):
    # Imports and environment compilation occur once for this whole invocation.
    emit("STAGE", phase="environment", limit_seconds=STAGE_SECONDS)
    import torch
    from unittest.mock import patch
    import run_final_ablations as f
    assert f.code_hash() == EXPECTED_CODE_HASH, "Scientific source changed"
    folder = a.out / ("s" + str(a.seed))
    plan = json.loads(f.PLAN.read_text())
    specs = {s["id"]: s for s in plan["arms"]}
    arms = a.arms.split(",") if a.arms else list(specs)
    assert len(arms) == len(set(arms)) and set(arms) <= specs.keys()
    started = time.monotonic()
    env = f.load_environment()
    idx = torch.randperm(len(env[5]), device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(142161))[:128]
    monitor = (idx, f.prepare(env[4], env[4].roots["fit"][idx]))
    common = torch.load(folder / "common.pt", map_location="cpu", weights_only=True)
    assets = torch.load(folder / "assets.pt", map_location="cuda", weights_only=True)
    assert common["seed"] == a.seed and common["code_hash"] == EXPECTED_CODE_HASH
    original_load = f.load_arm
    verified = set()
    replay_receipts = []

    def checked_load(args, *pos, **kw):
        model, cfg, saved = original_load(args, *pos, **kw)
        spec = pos[-1]
        arm = spec["id"]
        epoch = saved.get("epoch", 0)
        if epoch and arm not in verified:
            scores, _, _ = f.evaluate(model, env, monitor, full=epoch in f.SAVED)
            expected = saved["history"][-1]["scores"]
            error = max(abs(scores[n] - expected[n]) for n in expected)
            assert error < 3e-7, (arm, "checkpoint replay mismatch", error)
            verified.add(arm)
            replay_receipts.append(dict(arm=arm, epoch=epoch, max_score_error=error,
                                        checkpoint_sha256=f.sha(args.armdir / "latest.pt")))
            # Recover a completed atomic checkpoint if cancellation preceded JSON export.
            path = args.armdir / "training.json"
            exported = json.loads(path.read_text())["epoch"] if path.exists() else -1
            assert exported <= epoch
            if exported < epoch:
                f.fresh.write(path, dict(arm=arm, seed=a.seed, epoch=epoch,
                    history=saved["history"], calibration=saved["calibration"],
                    initial_scores=saved["initial_scores"],
                    checkpoint_sha256=f.sha(args.armdir / "latest.pt"),
                    HOLD_outcome_access=False, recovered_completed_checkpoint=True,
                    status="complete" if epoch == 16 else "stage_complete"))
            emit("REPLAY", **replay_receipts[-1])
        return model, cfg, saved

    def record(status, **extra):
        payload = dict(status=status, seed=a.seed, target_pass=a.through,
            environment_loads=1, science_code_hash=EXPECTED_CODE_HASH,
            driver_sha256=f.sha(Path(__file__)), run_id=os.environ.get("GITHUB_RUN_ID"),
            elapsed_seconds=time.monotonic()-started, rows=progress(folder, arms),
            checkpoint_replays=replay_receipts, HOLD_outcome_access=False, **extra)
        f.fresh.write(a.out / "resident_progress.json", payload)
        emit("PROGRESS", status=status, rows=payload["rows"],
             elapsed_seconds=payload["elapsed_seconds"])

    record("environment_ready")
    # Two-pass stages retain the original endpoint and stay below the same 90s cap.
    for through in range(2, a.through + 1, 2):
        for arm in arms:
            path = folder / arm / "training.json"
            if path.exists() and json.loads(path.read_text())["epoch"] >= through:
                continue
            if time.time() + STAGE_SECONDS >= a.deadline:
                record("user_time_cap")
                return
            emit("STAGE", phase="train", arm=arm, through=through,
                 limit_seconds=STAGE_SECONDS)
            args = SimpleNamespace(out=a.out, folder=folder, armdir=folder / arm,
                                   seed=a.seed, arm=arm, through=through)
            gate = json.loads((args.armdir / "integration.json").read_text())
            assert gate["passed"] and gate["code_hash"] == EXPECTED_CODE_HASH
            with patch.object(f, "load_arm", checked_load):
                f.train_stage(args, env, monitor, common, assets, specs[arm])
            gc.collect()
            record("stage_complete", last_arm=arm, last_pass=through)
        f.summarize(SimpleNamespace(folder=folder, seed=a.seed), plan)
    record("target_complete")


def supervise(a):
    command = [sys.executable, "-u", getattr(a, "worker_script", __file__), "--worker", "--out", str(a.out),
               "--seed", str(a.seed), "--through", str(a.through),
               "--deadline", str(a.deadline)]
    if a.arms:
        command += ["--arms", a.arms]
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, start_new_session=True)
    lines = queue.Queue()
    def read():
        for line in child.stdout:
            lines.put(line)
        lines.put(None)
    threading.Thread(target=read, daemon=True).start()
    stage_deadline = time.monotonic() + STAGE_SECONDS
    try:
        while True:
            remaining = min(stage_deadline-time.monotonic(), a.deadline-time.time())
            if remaining <= 0:
                emit("TIMEOUT", user_deadline_reached=time.time() >= a.deadline)
                return 124
            try:
                line = lines.get(timeout=min(1., remaining))
            except queue.Empty:
                continue
            if line is None:
                return child.wait()
            print(line, end="", flush=True)
            if line.startswith("RESIDENT_STAGE "):
                stage_deadline = time.monotonic() + STAGE_SECONDS
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=123460)
    ap.add_argument("--through", type=int, choices=range(2,17,2), default=8)
    ap.add_argument("--arms", default="")
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--worker", action="store_true")
    a = ap.parse_args()
    if a.worker:
        worker(a)
    else:
        raise SystemExit(supervise(a))


if __name__ == "__main__":
    main()
