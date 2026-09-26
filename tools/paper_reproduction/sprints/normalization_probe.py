"""Test FIT-only BatchNorm recalibration with all AdaPert weights frozen.

This diagnoses stochastic-training versus deterministic-inference mismatch. It is
not retraining, author-method reproduction, checkpoint selection, or test access.
"""

from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from typing import Any
import torch
from torch import nn
from tools.paper_reproduction.native_data import save_json, sha
from tools.paper_reproduction.v1_fidelity.data import prepare
from tools.paper_reproduction.selector_experiment.diagnostics import (
    PRIMARY,
    load_parent,
    predict,
    query_groups,
    reduce_groups,
    score_predictions,
)


@torch.no_grad()
def fit_mean_reference(data: dict[str, Any]) -> dict[str, float]:
    """Predict a single FIT treated-cell-average delta on validation matched controls."""
    train = data["datasets"]["train"]
    ctrl_id = len(data["names"]) - 1
    valid = train["group_node"] != ctrl_id
    weights = train["group_count"][valid].double()
    truth = train["group_truth"][valid].double()
    controls = train["controls"][train["group_control"][valid]].double()
    delta = ((truth - controls) * weights[:, None]).sum(0) / weights.sum()
    dataset = data["datasets"]["val"]
    _, ids, inv, controls_v, counts = query_groups(
        dataset, ctrl_id, torch.device("cuda")
    )
    estimate = reduce_groups(controls_v, inv, counts, len(ids)) + delta.cuda()[None]
    metrics, _ = score_predictions(estimate, dataset, data["global_control"], ctrl_id)
    return metrics


@torch.no_grad()
def probe(data: dict[str, Any], checkpoint: Path, output: Path) -> dict[str, Any]:
    """Use identical FIT covariates for each predeclared normalization intervention."""
    report: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha(checkpoint),
        "training_updates": 0,
        "test_evaluated": False,
        "calibration": "4096 FIT cells, seed73, batches64; deterministic selector; dropout disabled",
    }
    for scope in ("unchanged", "decoder_only", "basal_and_decoder"):
        model, saved = load_parent(checkpoint, data)
        model.eval()
        nodes = model.node_states()
        targets = []
        if scope != "unchanged":
            for name, module in model.named_modules():
                if isinstance(module, nn.BatchNorm1d) and (
                    scope == "basal_and_decoder" or name.startswith("decoder.")
                ):
                    targets.append((name, module, module.momentum))
                    module.reset_running_stats()
                    module.momentum = None
                    module.train()
            train = data["datasets"]["train"]
            generator = torch.Generator().manual_seed(73)
            order = torch.randperm(len(train["node"]), generator=generator)[:4096]
            for start in range(0, len(order), 64):
                rows = order[start : start + 64]
                controls = train["controls"][train["control_index"][rows]].cuda()
                ids = train["node"][rows].cuda()
                model(controls, ids, nodes)
            for _, module, momentum in targets:
                module.momentum = momentum
        model.eval()
        parameters_identical = all(
            torch.equal(param.detach().cpu(), saved["model"][name].cpu())
            for name, param in model.named_parameters()
        )
        if not parameters_identical:
            raise RuntimeError("Frozen parameter changed during calibration")
        stats_changes = {}
        for name, module, _ in targets:
            stats_changes[name] = {
                "running_mean_change_RMS": float(
                    (
                        module.running_mean.cpu()
                        - saved["model"][name + ".running_mean"].cpu()
                    )
                    .square()
                    .mean()
                    .sqrt()
                ),
                "running_var_change_RMS": float(
                    (
                        module.running_var.cpu()
                        - saved["model"][name + ".running_var"].cpu()
                    )
                    .square()
                    .mean()
                    .sqrt()
                ),
            }
        result: dict[str, Any] = {
            "parameters_bitwise_unchanged": parameters_identical,
            "normalization_changes": stats_changes,
        }
        for draws in (0, 64):
            estimates, _, _ = predict(
                model,
                data["datasets"]["val"],
                len(data["names"]) - 1,
                draws=draws,
                seed=20260926,
            )
            metrics, _ = score_predictions(
                estimates[max(1, draws)],
                data["datasets"]["val"],
                data["global_control"],
                len(data["names"]) - 1,
            )
            shuffled, _, _ = predict(
                model,
                data["datasets"]["val"],
                len(data["names"]) - 1,
                draws=draws,
                seed=20260926,
                shuffle=True,
            )
            null, _ = score_predictions(
                shuffled[max(1, draws)],
                data["datasets"]["val"],
                data["global_control"],
                len(data["names"]) - 1,
            )
            result[f"draws{draws}"] = {
                "validation": metrics,
                "shuffled_query_validation": null,
                "query_specific_PD_benefit": metrics[PRIMARY] - null[PRIMARY],
            }
        report[scope] = result
        print(
            "NORMALIZATION_PROBE",
            checkpoint.name,
            scope,
            json.dumps(result),
            flush=True,
        )
        save_json(output / (checkpoint.stem + ".json"), report)
        del model, saved, nodes, targets, estimates, shuffled
        torch.cuda.empty_cache()
    if sha(checkpoint) != report["checkpoint_sha256"]:
        raise RuntimeError("Source checkpoint changed")
    return report


@torch.no_grad()
def main() -> None:
    """Run a bounded frozen-weight experiment on best and terminal GAT checkpoints."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    save_json(
        args.out / "protocol.json",
        {
            "variant_order": ["unchanged", "decoder_only", "basal_and_decoder"],
            "scored_split": "native_validation_only",
            "training_updates": 0,
            "test_evaluated": False,
            "learned_parameters_frozen": True,
            "calibration_source": "FIT predictor inputs only, no response labels",
            "FIT_mean_reference_uses_FIT_responses": True,
            "script_sha256": sha(Path(__file__)),
        },
    )
    data = prepare(args.root, args.out)
    reference = fit_mean_reference(data)
    save_json(args.out / "fit_mean_reference.json", reference)
    print("FIT_MEAN_REFERENCE", json.dumps(reference), flush=True)
    parent = args.root / "v1_fidelity/36266994314/v2_gat_control"
    for name in ("best.pt", "last.pt"):
        probe(data, parent / name, args.out)
    save_json(
        args.out / "completed.json",
        {
            "completed": True,
            "elapsed_seconds": time.monotonic() - started,
            "training_updates": 0,
            "test_evaluated": False,
            "RICO_target_passed": False,
        },
    )


if __name__ == "__main__":
    main()
