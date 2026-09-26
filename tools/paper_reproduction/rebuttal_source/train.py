"""Run one resumable, source-explicit AdaPert training segment on the authorized L4.

A segment stops after a bounded number of updates and saves optimizer/RNG state.
Only validation evaluates intermediate checkpoints; TEST is deliberately absent.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch

from tools.paper_reproduction.native_data import save_json, sha
from tools.paper_reproduction.rebuttal_source.data import prepare
from tools.paper_reproduction.rebuttal_source.model import RebuttalModel
from tools.paper_reproduction.selector_experiment.diagnostics import (
    PRIMARY,
    predict,
    score_predictions,
)
from tools.paper_reproduction.selector_experiment.train import atomic_save


@torch.no_grad()
def validation(model: RebuttalModel, data: dict, specificity: bool = False) -> dict:
    """Score deterministic and fixed16-draw inference without updating normalization buffers."""
    dataset = data["datasets"]["val"]
    ctrl = len(data["names"]) - 1
    report = {}
    for draws in (0, 16):
        values, ids, context = predict(model, dataset, ctrl, draws=draws, seed=20260926)
        metric, _ = score_predictions(
            values[max(1, draws)], dataset, data["global_control"], ctrl
        )
        report["MC16" if draws else "deterministic"] = metric
    model.eval()
    nodes = model.node_states()
    extra = model.components(ids, nodes)
    report["selected_nodes_mean"] = float(extra["selected_nodes"].float().mean())
    report["empty_fraction"] = float((extra["selected_nodes"] == 0).float().mean())
    report["context_centered_RMS"] = float(
        (extra["alignment_context"] - extra["alignment_context"].mean(0))
        .square()
        .mean()
        .sqrt()
    )
    if specificity:
        shuffled, _, _ = predict(
            model, dataset, ctrl, draws=16, seed=20260926, shuffle=True
        )
        report["MC16_shuffled"], _ = score_predictions(
            shuffled[16], dataset, data["global_control"], ctrl
        )
    return report


def snapshot(
    model,
    optimizer,
    scheduler,
    step,
    epoch,
    offset,
    order,
    history,
    best,
    identity,
    row_rng,
    totals=None,
    batches=0,
):
    """Capture each stream and unfinished epoch, permitting a true short-segment resume."""
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "epoch": epoch,
        "offset": offset,
        "order": order.cpu(),
        "history": history,
        "best": best,
        "identity": identity,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "row_rng": row_rng.get_state(),
        "selector_rng": model.selector_rng.get_state(),
        "totals": totals or {},
        "batches": batches,
    }


def restore_snapshot(saved, model, optimizer, scheduler, row_rng) -> None:
    """Restore weights and every random stream after object construction."""
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    random.setstate(saved["python_rng"])
    np.random.set_state(saved["numpy_rng"])
    torch.set_rng_state(saved["torch_rng"].cpu())
    torch.cuda.set_rng_state_all([v.cpu() for v in saved["cuda_rng"]])
    row_rng.set_state(saved["row_rng"].cpu())
    model.selector_rng.set_state(saved["selector_rng"].cpu())


def evaluation_due(step: int, history: list) -> bool:
    """Validation has a fixed step schedule, independent of interruption boundaries."""
    return (step == 0 or step % 512 == 0) and (
        not history or history[-1]["step"] != step
    )


def main() -> None:
    """Fit the next segment, with a wall-clock guard that saves rather than discards work."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--scope", choices=("global", "rooted"), required=True)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--seconds", type=int, default=420)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if (
        not args.experiment.replace("_", "").isascii()
        or not args.experiment.replace("_", "").isalnum()
        or args.steps < 1
        or args.steps > 2048
        or not 1 <= args.seconds <= 480
    ):
        raise ValueError("Invalid bounded-segment identifier/budget")
    if not torch.cuda.is_available():
        raise RuntimeError("L4 required")
    torch.set_num_threads(4)
    started = time.monotonic()
    termination = {"requested": False}

    def request_stop(signum, frame):
        """Finish the current update and preserve resumable state on termination."""
        termination["requested"] = True

    signal.signal(signal.SIGTERM, request_stop)
    out = args.root / "rebuttal_source" / args.experiment / args.scope
    out.mkdir(parents=True, exist_ok=True)
    data = prepare(args.root, out)
    source_paths = [
        Path(__file__),
        Path(__file__).with_name("model.py"),
        Path(__file__).with_name("data.py"),
        Path("tools/paper_reproduction/selector_experiment/model.py"),
        Path("tools/paper_reproduction/selector_experiment/diagnostics.py"),
        Path("tools/paper_reproduction/v1_fidelity/model.py"),
        Path("tools/paper_reproduction/v1_fidelity/data.py"),
        Path("tools/paper_reproduction/native_data.py"),
        Path("tools/paper_reproduction/selector_experiment/train.py"),
    ]
    identity = {
        "source_sha256": {str(p): sha(p) for p in source_paths},
        "scope": args.scope,
        "seed": args.seed,
        "data_schema": data["metadata"]["schema"],
        "source_data": data["metadata"]["source_sha256"],
        "cache_sha256": sha(args.root / "adapert_rebuttal_source_data_v1.pt"),
        "validation_steps": "0 then every512, independent of segment boundaries",
        "scheduler": "ReduceLROnPlateau factor.5 patience8 abs_threshold1e-5 min_lr1e-5; step only after nonzero validation step",
        "semantic_archive_sha256": data["metadata"]["semantics"]["archive_sha256"],
        "native_surface": "82validation/272test/5000outputs; no RICO",
        "optimizer": "AdamW lr.001 WD.0001",
        "batch": 64,
        "primary_selection": "MC16 global-control validation genePD",
        "temperature": 1.0,
        "threshold": 0.1,
        "reconstruction": "gene mean",
        "lambda_non": 0.01,
        "lambda_align": 0.1,
        "attention_pooling": "unnormalized thresholded probability-weighted sum",
        "node_semantics": "continuous learned identity plus Model3 projection",
        "no_test_selection": True,
        "exact_author_implementation": False,
    }
    identity_file = out / "identity.json"
    if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
        raise ValueError("Cannot resume altered source or settings")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = RebuttalModel(data, args.scope).cuda()
    model.selector_rng.manual_seed(args.seed + 100003)
    row_rng = torch.Generator(device="cuda").manual_seed(args.seed + 200003)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=8,
        threshold=1e-5,
        threshold_mode="abs",
        min_lr=1e-5,
    )
    train = data["datasets"]["train"]
    x = train["x"].cuda()
    ids = train["node"].cuda()
    controls = train["controls"].cuda()
    ci = train["control_index"].cuda()
    deg = data["deg"].cuda()
    step = epoch = offset = 0
    order = torch.randperm(len(x), generator=row_rng, device="cuda")
    history = []
    best = {"score": -1e30, "step": 0, "model": None}
    totals = {}
    batches = 0
    if (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Saved scientific identity differs")
        restore_snapshot(saved, model, optimizer, scheduler, row_rng)
        step, epoch, offset = saved["step"], saved["epoch"], saved["offset"]
        order = saved["order"].cuda()
        history, best = saved["history"], saved["best"]
        totals, batches = saved.get("totals", {}), saved.get("batches", 0)
        print("REBUTTAL_RESUMED", step, flush=True)
        del saved
    save_json(identity_file, identity)
    starting_step = step
    stop = "step_budget"
    print(
        "REBUTTAL_TRAIN_STARTED",
        args.scope,
        "start_step",
        step,
        "parameters",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    while True:
        due = evaluation_due(step, history)
        boundary = (
            step == starting_step
            or step % 128 == 0
            or step == starting_step + args.steps
        )
        time_stop = (
            time.monotonic() - started >= args.seconds or termination["requested"]
        )
        if boundary or time_stop or due:
            if due:
                metric = validation(model, data, specificity=step > 0)
                score = metric["MC16"][PRIMARY]
                if score > best["score"] + 1e-5:
                    best = {
                        "score": score,
                        "step": step,
                        "model": {
                            n: v.detach().cpu().clone()
                            for n, v in model.state_dict().items()
                        },
                    }
                if step > 0:
                    scheduler.step(score)
                row = {
                    "step": step,
                    "epoch": epoch,
                    "validation": metric,
                    "best_score": best["score"],
                    "best_step": best["step"],
                    "lr": optimizer.param_groups[0]["lr"],
                    "losses": {k: v / max(1, batches) for k, v in totals.items()},
                    "segment_seconds": time.monotonic() - started,
                }
                history.append(row)
                totals = {}
                batches = 0
                print("REBUTTAL_VALIDATION", args.scope, json.dumps(row), flush=True)
            atomic_save(
                out / "last.pt",
                snapshot(
                    model,
                    optimizer,
                    scheduler,
                    step,
                    epoch,
                    offset,
                    order,
                    history,
                    best,
                    identity,
                    row_rng,
                    totals,
                    batches,
                ),
            )
            atomic_save(
                out / "selected.pt",
                {"model": best["model"], "step": best["step"], "identity": identity},
            )
            save_json(out / "history.json", {"history": history})
            if time_stop or step >= starting_step + args.steps:
                stop = "checkpointed_time_boundary" if time_stop else "step_budget"
                break
        if offset + 64 > len(x):
            epoch += 1
            offset = 0
            order = torch.randperm(len(x), generator=row_rng, device="cuda")
        rows = order[offset : offset + 64]
        offset += 64
        model.train()
        basal = controls[ci[rows]]
        prediction, extra = model(basal, ids[rows])
        loss, terms = model.loss(
            prediction, x[rows], basal, deg[ids[rows]], extra, data["huber_delta"]
        )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite reconstruction objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step % 256 == 0 and any(
            p.grad is not None and not bool(torch.isfinite(p.grad).all())
            for p in model.parameters()
        ):
            raise RuntimeError("Nonfinite parameter gradient")
        optimizer.step()
        step += 1
        batches += 1
        for k, v in terms.items():
            totals[k] = totals.get(k, 0.0) + float(v.detach())
        if step % 128 == 0:
            save_json(
                out / "progress.json",
                {
                    "state": "training",
                    "step": step,
                    "epoch": epoch,
                    "loss": float(loss.detach()),
                    "seconds": time.monotonic() - started,
                },
            )
            print(
                "REBUTTAL_PROGRESS", args.scope, step, float(loss.detach()), flush=True
            )
    result = {
        "state": "segment_completed",
        "start_step": starting_step,
        "end_step": step,
        "epoch": epoch,
        "stop": stop,
        "best_step": best["step"],
        "best_validation": best["score"],
        "last_validation": history[-1]["validation"],
        "last_evaluated_step": history[-1]["step"],
        "seconds": time.monotonic() - started,
        "test_evaluated": False,
        "convergence_claim": False,
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "source": os.environ.get("GITHUB_SHA"),
    }
    save_json(out / f"segment_{starting_step}_{step}.json", result)
    save_json(out / "progress.json", result)
    print("REBUTTAL_SEGMENT_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
