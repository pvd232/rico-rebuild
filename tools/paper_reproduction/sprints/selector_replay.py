"""Short, read-only diagnosis of saved AdaPert selectors on native validation.

An interrupted parent is eligible only as a saved checkpoint, never as a completed
training result. No optimizer, training loop or test-score call is present.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tools.paper_reproduction.native_data import save_json, sha
from tools.paper_reproduction.selector_experiment.diagnostics import (
    PRIMARY,
    conditioning_report,
    evaluate,
    load_parent,
    matrix_report,
    predict,
    score_predictions,
)
from tools.paper_reproduction.v1_fidelity.data import prepare


def checkpoint_sprint(
    data: dict[str, Any], parent: Path, output: Path
) -> dict[str, Any]:
    """Compare predeclared inference changes without selecting or training a model."""
    started = time.monotonic()
    path = parent / "best.pt"
    digest = sha(path)
    model, state = load_parent(path, data)
    dataset = data["datasets"]["val"]
    ctrl = len(data["names"]) - 1
    baseline, original, ids, _ = evaluate(model, data, "val")
    error = max(abs(baseline[key] - state["validation"][key]) for key in baseline)
    if error > 1e-6:
        raise ValueError(f"Saved validation replay differs by {error}")
    report: dict[str, Any] = {
        "parent_checkpoint": str(path),
        "parent_sha256": digest,
        "selected_epoch": state["epoch"],
        "parent_status": "completed"
        if (parent / "result.json").exists()
        else "interrupted; saved checkpoint only",
        "surface": "native_validation_82_perturbations_5000_genes",
        "test_evaluated": False,
        "training_updates": 0,
        "validation_replay_error": error,
        "binary_deterministic": baseline,
        "conditioning_binary": conditioning_report(model, ids, data["global_control"]),
        "node_geometry": matrix_report(model.node_states()),
        "source_commit": os.environ.get("GITHUB_SHA"),
    }
    arrays: dict[str, Any] = {
        "perturbation_ids": ids.cpu().numpy(),
        "binary": original.cpu().numpy(),
    }
    fixed = {
        "group_node": ids.cpu(),
        "group_control": torch.zeros(len(ids), dtype=torch.long),
        "controls": data["global_control"][None].cpu(),
        "group_count": torch.ones(len(ids), dtype=torch.long),
    }
    settings = [
        ("binary", 0, 20260926),
        ("weighted", 0, 20260926),
        ("binary", 64, 20260926),
        ("binary", 64, 20260927),
    ]
    for pooling, draws, seed in settings:
        label = f"{pooling}_draws{draws}_seed{seed}"
        estimates, _, contexts = predict(
            model,
            dataset,
            ctrl,
            draws=draws,
            seed=seed,
            pooling=pooling,
            keep_prefixes=True,
        )
        final = estimates[max(1, draws)]
        metrics, row_scores = score_predictions(
            final, dataset, data["global_control"], ctrl
        )
        shuffled, _, _ = predict(
            model, dataset, ctrl, draws=draws, seed=seed, pooling=pooling, shuffle=True
        )
        shuffled_metrics, shuffled_rows = score_predictions(
            shuffled[max(1, draws)], dataset, data["global_control"], ctrl
        )
        fixed_pred, _, _ = predict(
            model, fixed, ctrl, draws=draws, seed=seed, pooling=pooling
        )
        item: dict[str, Any] = {
            "metrics": metrics,
            "shuffled_query_metrics": shuffled_metrics,
            "unshuffled_minus_shuffled_PD": metrics[PRIMARY]
            - shuffled_metrics[PRIMARY],
            "mean_context_geometry": matrix_report(contexts),
            "fixed_control_prediction_geometry": matrix_report(
                fixed_pred[max(1, draws)]
            ),
            "prediction_RMS_change_from_binary": float(
                (final - original).square().mean().sqrt()
            ),
        }
        if 16 in estimates:
            item["MC16_metrics"], _ = score_predictions(
                estimates[16], dataset, data["global_control"], ctrl
            )
            item["MC16_to_MC64_prediction_RMS"] = float(
                (estimates[16] - final).square().mean().sqrt()
            )
        report[label] = item
        arrays[label] = final.cpu().numpy()
        arrays[label + "_row_PD"] = row_scores[PRIMARY]
        arrays[label + "_shuffled_row_PD"] = shuffled_rows[PRIMARY]
        print("SPRINT_RESULT", parent.name, label, json.dumps(item), flush=True)
    model.pooling = "weighted"
    report["conditioning_weighted"] = conditioning_report(
        model, ids, data["global_control"]
    )
    trial0 = arrays["binary_draws64_seed20260926"]
    trial1 = arrays["binary_draws64_seed20260927"]
    report["MC64_repeat_prediction_RMS"] = float(
        np.sqrt(np.mean((trial0 - trial1) ** 2))
    )
    report["elapsed_seconds"] = time.monotonic() - started
    if sha(path) != digest:
        raise RuntimeError("Parent checkpoint changed during read-only sprint")
    save_json(output / (parent.name + ".json"), report)
    np.savez_compressed(output / (parent.name + ".npz"), **arrays)
    del model, state, final, original, estimates, shuffled, fixed_pred
    torch.cuda.empty_cache()
    return report


@torch.no_grad()
def main() -> None:
    """Run two frozen-checkpoint checks; preserve the cancelled training campaign."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("Authorized L4 required")
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    save_json(
        args.out / "protocol.json",
        {
            "native_validation_only": True,
            "test_evaluated": False,
            "training_updates": 0,
            "parent": str(args.parent),
            "max_compute_seconds": 480,
            "settings": "binary deterministic; weighted deterministic; binary MC64 two fixed seeds; query permutation for each",
            "weighted_is_paper_equation13": False,
            "MC_rule": "average decoded predictions; common noise across query identities; dropout/BatchNorm in eval mode",
            "selection": "none: all results retained; no threshold or checkpoint tuning",
            "script_sha256": sha(Path(__file__)),
            "source_commit": os.environ.get("GITHUB_SHA"),
        },
    )
    data = prepare(args.root, args.out)
    reports = {}
    for name in ("equation6_mean", "v2_gat_control"):
        reports[name] = checkpoint_sprint(data, args.parent / name, args.out)
    save_json(
        args.out / "completed.json",
        {
            "completed": True,
            "parents": list(reports),
            "seconds": time.monotonic() - started,
            "test_evaluated": False,
            "training_updates": 0,
            "RICO_target_passed": False,
        },
    )
    print("SPRINT_COMPLETE", time.monotonic() - started, flush=True)


if __name__ == "__main__":
    main()
