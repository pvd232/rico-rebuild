"""Test conditional-mean reconstruction targets as unbiased cell-noise variance reduction.

Each arm starts from the same preserved GAT weights with a fresh optimizer.
The alignment target remains the original individual cell. This is not a continuation
or an exact author-code reproduction. Only training cells supply gradients.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tools.paper_reproduction.native_data import save_json, sha
from tools.paper_reproduction.selector_experiment.diagnostics import (
    PRIMARY,
    load_parent,
    predict,
    score_predictions,
)
from tools.paper_reproduction.selector_experiment.train import atomic_save
from tools.paper_reproduction.v1_fidelity.data import prepare

ARMS = ("single_cell_mse", "conditional_mean_mse")
STEPS = 1024
CHECKS = (0, 256, 512, 1024)
SEED = 123460


def seed_streams(model: Any) -> torch.Generator:
    """Match input rows/dropout and isolate selector noise between the two arms."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model.selector_rng.manual_seed(SEED + 1)
    return torch.Generator(device="cuda").manual_seed(SEED + 2)


def score_validation(model: Any, data: dict) -> dict:
    """Use a fixed MC64 validation rule and a matched cyclic-query null."""
    dataset = data["datasets"]["val"]
    ctrl = len(data["names"]) - 1
    result = {}
    for shuffled in (False, True):
        values, _, _ = predict(
            model, dataset, ctrl, draws=64, seed=20260926, shuffle=shuffled
        )
        metric, _ = score_predictions(values[64], dataset, data["global_control"], ctrl)
        result["shuffled" if shuffled else "correct"] = metric
    deterministic, _, _ = predict(model, dataset, ctrl)
    result["deterministic"], _ = score_predictions(
        deterministic[1], dataset, data["global_control"], ctrl
    )
    result["correct_minus_shuffled_PD"] = (
        result["correct"][PRIMARY] - result["shuffled"][PRIMARY]
    )
    return result


def state_snapshot(
    model: Any,
    optimizer: Any,
    generator: Any,
    step: int,
    history: list,
    best: dict,
    identity: dict,
) -> dict:
    """Checkpoint parameters, optimizer and all three stochastic streams at a sprint boundary."""
    return dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        step=step,
        history=history,
        best=best,
        identity=identity,
        python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all(),
        row_rng=generator.get_state(),
        selector_rng=model.selector_rng.get_state(),
    )


def run_arm(
    data: dict, parent: Path, out: Path, reduction: str, identity: dict
) -> dict:
    """Apply 1024 matched updates with raw or conditionally averaged reconstruction only."""
    out.mkdir(parents=True, exist_ok=True)
    identity = {**identity, "reconstruction_target": reduction}
    if (out / "result.json").exists():
        prior = json.loads((out / "result.json").read_text())
        if prior["identity"] != identity:
            raise ValueError("Changed identity cannot reuse a result")
        return prior
    model, original = load_parent(parent, data)
    model.config = replace(
        model.config, reconstruction_reduction="sum_genes_mean_cells"
    )
    model.training_noise = True
    model.pooling = "binary"
    # Both arms reset optimizer moments; old large-loss moments are not a confound.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    generator = seed_streams(model)
    train = data["datasets"]["train"]
    x = train["x"].cuda()
    ids = train["node"].cuda()
    ci = train["control_index"].cuda()
    control = train["controls"].cuda()
    deg = data["deg"].cuda()
    keys = torch.stack((train["node"], train["control_index"]), dim=1)
    pairs, inverse = torch.unique(keys, dim=0, return_inverse=True)
    if not torch.equal(pairs[:, 0], train["group_node"]) or not torch.equal(
        pairs[:, 1], train["group_control"]
    ):
        raise ValueError("Conditional-mean join does not match saved group axes")
    group_targets = train["group_truth"].cuda()
    inverse = inverse.cuda()
    start_step, history, best = 0, [], {"score": -1e30, "step": 0, "model": None}
    if (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Changed scientific identity cannot resume")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_step, history, best = saved["step"], saved["history"], saved["best"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        generator.set_state(saved["row_rng"])
        model.selector_rng.set_state(saved["selector_rng"])
        del saved
    started = time.monotonic()
    for step in range(start_step, STEPS + 1):
        if step in CHECKS and (not history or history[-1]["step"] < step):
            metrics = score_validation(model, data)
            row = {
                "step": step,
                "validation": metrics,
                "elapsed_seconds": time.monotonic() - started,
            }
            history.append(row)
            if metrics["correct"][PRIMARY] > best["score"]:
                best = {
                    "score": metrics["correct"][PRIMARY],
                    "step": step,
                    "model": {
                        n: v.detach().cpu().clone()
                        for n, v in model.state_dict().items()
                    },
                }
            atomic_save(
                out / "last.pt",
                state_snapshot(
                    model, optimizer, generator, step, history, best, identity
                ),
            )
            save_json(out / "history.json", {"history": history})
            print(
                "CONDITIONAL_MEAN_CHECK",
                reduction,
                step,
                json.dumps(metrics),
                flush=True,
            )
        if step == STEPS:
            break
        model.train()
        rows = torch.randint(len(x), (64,), device="cuda", generator=generator)
        basal = control[ci[rows]]
        predicted, extra = model(basal, ids[rows])
        loss, terms = model.loss(
            predicted, x[rows], basal, deg[ids[rows]], extra, data["huber_delta"]
        )
        if reduction == "conditional_mean_mse":
            # E[||f-y||^2 | p,c] = ||f-E[y|p,c]||^2 + constant.
            # Only reconstruction is integrated out; alignment still uses this raw cell.
            conditional_recon = (
                (predicted - group_targets[inverse[rows]]).square().sum(-1).mean()
            )
            loss = (
                conditional_recon
                + model.config.lambda_non * terms["nonDEG_Huber_sum"]
                + model.config.lambda_align * terms["response_alignment"]
            )
            terms["conditional_mean_reconstruction"] = conditional_recon
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step % 256 == 0:
            if any(
                p.grad is not None and not bool(torch.isfinite(p.grad).all())
                for p in model.parameters()
            ):
                raise RuntimeError("Nonfinite gradient")
            save_json(
                out / "terms.json",
                {"step": step, **{n: float(t.detach()) for n, t in terms.items()}},
            )
        optimizer.step()
    selected = next(row for row in history if row["step"] == best["step"])
    atomic_save(
        out / "selected.pt",
        {"model": best["model"], "step": best["step"], "identity": identity},
    )
    if sha(parent) != identity["parent_sha256"]:
        raise RuntimeError("Original checkpoint changed")
    result = {
        "identity": identity,
        "completed_updates": STEPS,
        "selected_update": best["step"],
        "selected_validation": selected["validation"],
        "terminal_validation": history[-1]["validation"],
        "seconds": time.monotonic() - started,
        "test_evaluated": False,
        "convergence_claim": False,
    }
    save_json(out / "result.json", result)
    del model, optimizer, original, x, ids, ci, control, deg, best
    torch.cuda.empty_cache()
    return result


def main() -> None:
    """Predeclare the paired test, preserve each completed arm, then publish the comparison."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Use authorized L4")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    data = prepare(args.root, args.out)
    parent = args.root / "v1_fidelity/36266994314/v2_gat_control/last.pt"
    identity = {
        "parent_sha256": sha(parent),
        "script_sha256": sha(Path(__file__)),
        "model_sha256": sha(Path("tools/paper_reproduction/v1_fidelity/model.py")),
        "source_data": data["metadata"]["source_sha256"],
        "seed": SEED,
        "steps": STEPS,
        "batch": 64,
        "sampling": "with replacement, same IDs and independent selector/dropout streams",
        "optimizer": "fresh AdamW for both arms",
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "selection": "native validation global-control MC64, fixed seed20260926",
        "checkpoint_schedule": list(CHECKS),
        "surface": "native NOT RICO",
        "test_used": False,
    }
    if (args.out / "protocol.json").exists() and json.loads(
        (args.out / "protocol.json").read_text()
    ) != identity:
        raise ValueError("Existing sprint protocol changed")
    save_json(args.out / "protocol.json", identity)
    results = []
    for arm in ARMS:
        results.append(run_arm(data, parent, args.out / arm, arm, identity))
    save_json(
        args.out / "completed.json",
        {
            "completed": True,
            "results": results,
            "training_updates_total": 2 * STEPS,
            "interpretation": "paired reconstruction-gradient variance reduction; individual-cell alignment unchanged",
            "test_evaluated": False,
            "production_promoted": False,
        },
    )


if __name__ == "__main__":
    main()
