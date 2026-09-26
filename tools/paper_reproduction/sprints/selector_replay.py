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
from tools.paper_reproduction.v1_fidelity.model import AdaPertV1, ModelConfig
from tools.paper_reproduction.train_campaign import evaluate as original_evaluate


def checkpoint_sprint(
    data: dict[str, Any], parent: Path, output: Path, checkpoint_name: str = "best.pt"
) -> dict[str, Any]:
    """Compare predeclared inference changes without selecting or training a model."""
    started = time.monotonic()
    path = parent / checkpoint_name
    digest = sha(path)
    model, state = load_parent(path, data)
    dataset = data["datasets"]["val"]
    ctrl = len(data["names"]) - 1
    baseline, original, ids, _ = evaluate(model, data, "val")
    recorded = (
        state["validation"]
        if "validation" in state
        else state["history"][-1]["validation"]
    )
    error = max(abs(baseline[key] - recorded[key]) for key in baseline)
    # Check the original batched forward, not just aggregate score tolerance.
    canonical = AdaPertV1(
        data["edge"].cuda(),
        data["metadata"]["graph_nodes"],
        data["semantics"].cuda(),
        len(data["metadata"]["genes"]),
        ModelConfig(**state["config"]["model"]),
    ).cuda()
    canonical.load_state_dict(state["model"])
    canonical.eval()
    direct_metrics, direct_arrays = original_evaluate(
        canonical, "adapert", dataset, data["global_control"], ctrl, True
    )
    assert direct_arrays is not None
    np.testing.assert_array_equal(ids.cpu().numpy(), direct_arrays["perturbation_ids"])
    delta = original - torch.as_tensor(
        direct_arrays["predicted_expression"], device="cuda"
    )
    replay = {
        "saved_metric_max_error": error,
        "original_forward_metric_error": max(
            abs(baseline[k] - direct_metrics[k]) for k in baseline
        ),
        "prediction_max_abs_error": float(delta.abs().max()),
        "prediction_RMS_error": float(delta.square().mean().sqrt()),
        "note": "Canonical original batched forward versus unique-query vectorization; not bitwise equality.",
    }
    save_json(output / (parent.name + "_replay_check.json"), replay)
    print("REPLAY_CHECK", parent.name, json.dumps(replay), flush=True)
    replay["strict_original_guard_passed"] = (
        error <= 1e-6 and replay["prediction_max_abs_error"] <= 1e-4
    )
    # This is a diagnostic, not a replay certificate: retained finite discrepancies
    # are outcomes to explain, not a reason to suppress the remaining probes.
    if not all(np.isfinite(v) for v in replay.values() if isinstance(v, float)):
        raise ValueError("Nonfinite replay observation")
    replay["original_batched_global_control_gene_PD"] = direct_metrics[PRIMARY]
    nodes_shared = model.node_states()
    valid_groups = dataset["group_node"] != ctrl
    group_ids = dataset["group_node"][valid_groups].cuda()
    _, inverse_groups = torch.unique(group_ids, sorted=True, return_inverse=True)
    unique_fields = model.components(ids, nodes_shared)
    split_fields = [
        model.components(group_ids[i : i + 64], nodes_shared)
        for i in range(0, len(group_ids), 64)
    ]
    split_probability = torch.cat([f["probability"] for f in split_fields])
    split_gates = torch.cat([f["gates"] for f in split_fields])
    replay["same_nodes_batch_probability_max_difference"] = float(
        (split_probability - unique_fields["probability"][inverse_groups]).abs().max()
    )
    replay["same_nodes_batch_gate_disagreements"] = int(
        ((split_gates > 0) != (unique_fields["gates"][inverse_groups] > 0)).sum()
    )
    save_json(output / (parent.name + "_replay_check.json"), replay)
    print("BATCH_SENSITIVITY", parent.name, json.dumps(replay), flush=True)
    del nodes_shared, unique_fields, split_fields, split_probability, split_gates
    del canonical, direct_arrays
    report: dict[str, Any] = {
        "parent_checkpoint": str(path),
        "parent_sha256": digest,
        "checkpoint_epoch": state["epoch"],
        "checkpoint_role": "validation-selected"
        if checkpoint_name == "best.pt"
        else "terminal endpoint; NOT reselected",
        "training_endpoint": state["history"][-1] if "history" in state else None,
        "parent_status": "completed"
        if (parent / "result.json").exists()
        else "interrupted; saved checkpoint only",
        "surface": "native_validation_82_perturbations_5000_genes",
        "test_evaluated": False,
        "training_updates": 0,
        "validation_replay_error": error,
        "canonical_forward_check": replay,
        "binary_deterministic": baseline,
        "conditioning_binary": conditioning_report(model, ids, data["global_control"]),
        "node_geometry": matrix_report(model.node_states()),
        "source_commit": os.environ.get("GITHUB_SHA"),
    }
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(1)
        fresh = (
            AdaPertV1(
                data["edge"].cuda(),
                data["metadata"]["graph_nodes"],
                data["semantics"].cuda(),
                len(data["metadata"]["genes"]),
                ModelConfig(**state["config"]["model"]),
            )
            .cuda()
            .eval()
        )
        report["fresh_random_node_geometry_NOT_original_saved_init"] = matrix_report(
            fresh.node_states()
        )
        del fresh
    if parent.name == "equation6_mean":
        h = model.structural.first_projection.weight
        stages = {"learned_first_projection": matrix_report(h)}
        h = torch.sparse.mm(model.structural.operator, h)
        stages["after_mean1"] = matrix_report(h)
        for i, layer in enumerate(model.structural.layers, start=2):
            h = layer(torch.sparse.mm(model.structural.operator, h))
            stages[f"after_mean{i}"] = matrix_report(h)
        report["learned_structural_stages"] = stages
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
    parser.add_argument(
        "--checkpoint-name", choices=("best.pt", "last.pt"), default="best.pt"
    )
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
            "checkpoint_name": args.checkpoint_name,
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
        reports[name] = checkpoint_sprint(
            data, args.parent / name, args.out, args.checkpoint_name
        )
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
