"""Separate weak FIT conditioning from transfer failure using frozen GAT weights.

No optimizer, test scoring, buffer calibration, new checkpoint selection, or
architecture changes. Additional residual scores are diagnostics, not gene PD.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tools.paper_reproduction.native_data import save_json, sha
from tools.paper_reproduction.selector_experiment.diagnostics import (
    PRIMARY,
    load_parent,
    predict,
    query_groups,
    reduce_groups,
    row_correlations,
    score_predictions,
)
from tools.paper_reproduction.v1_fidelity.data import prepare


def input_view(dataset: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Give prediction generation inputs and cell multiplicities, never targets."""
    keys = ("group_node", "group_control", "controls", "group_count")
    return {key: dataset[key] for key in keys}


def reference_delta(train: dict[str, torch.Tensor], ctrl_id: int) -> torch.Tensor:
    """Return the FIT treated-cell-weighted average matched-control response."""
    valid = train["group_node"] != ctrl_id
    weight = train["group_count"][valid].double()
    effects = (
        train["group_truth"][valid].double()
        - train["controls"][train["group_control"][valid]].double()
    )
    return (effects * weight[:, None]).sum(0) / weight.sum()


def residual_metrics(
    pred: torch.Tensor, truth: torch.Tensor, reference: torch.Tensor
) -> dict[str, float]:
    """Compare residuals after a FIT mean response; never relabel them gene PD."""
    predicted = pred.double() - reference.double()
    observed = truth.double() - reference.double()
    squared_error = (predicted - observed).square().sum()
    null_error = observed.square().sum().clamp_min(1e-30)
    return {
        "correlation_after_removing_FIT_mean_response_NOT_gene_PD": float(
            row_correlations(predicted, observed).mean()
        ),
        "response_RMSE": float((pred.double() - truth.double()).square().mean().sqrt()),
        "residual_SSE_improvement_over_FIT_mean": float(1 - squared_error / null_error),
        "predicted_residual_RMS": float(predicted.square().mean().sqrt()),
        "observed_residual_RMS": float(observed.square().mean().sqrt()),
    }


@torch.no_grad()
def main() -> None:
    """Evaluate all FIT and validation perturbations using two fixed checkpoints."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Authorized L4 is required")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    protocol = {
        "question": "Useful FIT perturbation conditioning versus failed validation transfer",
        "splits": ["train", "val"],
        "subset": "All treated perturbations; controls excluded",
        "checkpoints": ["v2_gat_control/best.pt", "v2_gat_control/last.pt"],
        "inference": ["deterministic", "MC64"],
        "MC_seed": 20260926,
        "shuffle": "One fixed cyclic permutation of sorted IDs within each split; descriptive, not a significance test",
        "common_noise": "Same draw per node across all queries and correct/permuted conditions",
        "null": "FIT treated-cell-weighted mean matched-control delta plus query matched controls",
        "FIT_null_is_in_sample": True,
        "prediction_receives_response_labels": False,
        "primary_report": "global_control_gene_PD",
        "new_checkpoint_selection": False,
        "training_updates": 0,
        "test_evaluated": False,
        "buffer_updates": False,
        "script_sha256": sha(Path(__file__)),
        "dependency_sha256": {
            str(p): sha(p)
            for p in [
                Path("tools/paper_reproduction/selector_experiment/diagnostics.py"),
                Path("tools/paper_reproduction/selector_experiment/model.py"),
                Path("tools/paper_reproduction/v1_fidelity/model.py"),
                Path("tools/paper_reproduction/v1_fidelity/data.py"),
            ]
        },
    }
    save_json(args.out / "protocol.json", protocol)
    data = prepare(args.root, args.out)
    ctrl_id = len(data["names"]) - 1
    delta = reference_delta(data["datasets"]["train"], ctrl_id).cuda()
    parent = args.root / "v1_fidelity/36266994314/v2_gat_control"
    for checkpoint_name in ("best.pt", "last.pt"):
        path = parent / checkpoint_name
        digest = sha(path)
        model, saved = load_parent(path, data)
        report: dict[str, Any] = {
            "checkpoint_sha256": digest,
            "checkpoint_epoch": saved["epoch"],
        }
        for split in ("train", "val"):
            dataset = data["datasets"][split]
            valid, unique, inv, control, counts = query_groups(
                dataset, ctrl_id, torch.device("cuda")
            )
            truth = reduce_groups(
                dataset["group_truth"][valid].cuda(), inv, counts, len(unique)
            )
            matched = reduce_groups(control, inv, counts, len(unique))
            reference = matched + delta[None]
            null, _ = score_predictions(
                reference, dataset, data["global_control"], ctrl_id
            )
            report[split] = {"perturbations": len(unique), "FIT_mean_reference": null}
            for draws in (0, 64):
                scores = {}
                predictions = {}
                for shuffle in (False, True):
                    estimate, ids, _ = predict(
                        model,
                        input_view(dataset),
                        ctrl_id,
                        draws=draws,
                        seed=20260926,
                        shuffle=shuffle,
                    )
                    if not torch.equal(ids, unique):
                        raise ValueError(
                            "Prediction and truth perturbation order differ"
                        )
                    prediction = estimate[max(1, draws)]
                    metrics, _ = score_predictions(
                        prediction, dataset, data["global_control"], ctrl_id
                    )
                    label = "shuffled" if shuffle else "correct"
                    scores[label] = {
                        **metrics,
                        **residual_metrics(prediction, truth, reference),
                    }
                    predictions[label] = prediction.cpu().numpy()
                scores["correct_minus_shuffled_global_gene_PD"] = (
                    scores["correct"][PRIMARY] - scores["shuffled"][PRIMARY]
                )
                report[split][f"draws{draws}"] = scores
                np.savez_compressed(
                    args.out / f"{path.stem}_{split}_draws{draws}.npz",
                    perturbation_ids=unique.cpu().numpy(),
                    correct=predictions["correct"],
                    shuffled=predictions["shuffled"],
                )
                save_json(args.out / f"{path.stem}.json", report)
                print(
                    "SPECIFICITY",
                    path.stem,
                    saved["epoch"],
                    split,
                    draws,
                    json.dumps(scores),
                    flush=True,
                )
        for name, value in model.state_dict().items():
            if not torch.equal(value.cpu(), saved["model"][name].cpu()):
                raise RuntimeError(f"Frozen model state changed: {name}")
        if sha(path) != digest:
            raise RuntimeError("Source checkpoint changed")
        report["all_parameters_and_buffers_unchanged"] = True
        save_json(args.out / f"{path.stem}.json", report)
        del model, saved, estimate, prediction, predictions
        torch.cuda.empty_cache()
    save_json(
        args.out / "completed.json",
        {
            "completed": True,
            "seconds": time.monotonic() - start,
            "training_updates": 0,
            "test_evaluated": False,
            "RICO_target_passed": False,
        },
    )


if __name__ == "__main__":
    main()
