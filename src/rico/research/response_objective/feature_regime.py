"""Run conditional query-feature cross-fitting with a fixed observed-effect objective."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from rico.domain.hopfield.model import configure_reproducible_torch
from rico.research.architecture_sweep.io import read, sha, write
from rico.research.matched_identity.inputs import SEEDS
from rico.research.matched_identity.runner import corr64

from .crossfit import prepare_query_features
from .objectives import donor_reference
from .study import load_data, run_one
from .teacher_geometry import entropy, teacher

ARMS = ("in_sample", "ridge_loo_query", "ridge_fivefold_query")
KEY_SOURCE = "observed_effect_svd64"
TEACHER = "decoded_effect_pearson"


def run(parent: Path, out: Path) -> None:
    """Freeze query intervention and train nine paired encoders before opening HOLD."""
    parent_spec = read(parent / "spec.json")
    if sha(parent / "summary.json") != read(parent / "verified.json")["summary_sha256"]:
        raise ValueError("Unverified teacher-geometry parent")
    out.mkdir(parents=True, exist_ok=False)
    configure_reproducible_torch(123457, torch.device("cuda"), fast_cuda=False)
    data = load_data(parent)
    features = prepare_query_features(data, parent, out)
    cpu = torch.load(parent / "data.pt", map_location="cpu", weights_only=True)
    cpu["query_family_by_arm"] = features
    torch.save(cpu, out / "data.pt")
    for name in (
        "scoring_source.json",
        "key_contracts.json",
        "observed_effect_svd64_transform.npz",
    ):
        shutil.copy2(parent / name, out / name)
    shutil.copy2(parent / "cloud_snapshot.ref.json", out / "parent_cloud.ref.json")
    spec = {
        **parent_spec,
        "stage": "stage3",
        "schema": "rico.response-objective.stage3.v1",
        "run_id": os.environ["GITHUB_RUN_ID"],
        "code_commit": os.environ["GITHUB_SHA"],
        "parent_run": parent_spec["run_id"],
        "dataset_sha256": sha(out / "data.pt"),
        "arms": list(ARMS),
        "teacher_geometries": [TEACHER],
        "loss_id": "response-loss-v1/decoded_effect_pearson",
        "intervention": "conditional ridge cross-fitting of FIT query only",
        "not_full_upstream_crossfit": True,
    }
    write(out / "spec.json", spec)
    shutil.copytree(
        Path(__file__).parent,
        out / "code",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copytree(Path("docs/experiments/response_objective"), out / "journal")
    data = load_data(out)
    original = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    references, contract = teacher(data, TEACHER, entropy(original))
    write(out / "teacher_contract.json", contract)
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            row = run_one(
                out,
                data,
                KEY_SOURCE,
                seed,
                references=references,
                output_name=arm,
                loss_id=contract["loss_id"],
            )
            row["query_feature_arm"] = arm
            if arm == "in_sample":
                old = torch.load(
                    parent / TEACHER / str(seed) / "checkpoint.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                new = torch.load(
                    out / arm / str(seed) / "checkpoint.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                if old["policy"] != new["policy"] or any(
                    not torch.equal(value, new["state_dict"][name])
                    for name, value in old["state_dict"].items()
                ):
                    raise ValueError("Feature-stage baseline fails Stage 2 parity")
                row["stage2_weights_and_policy_exact"] = True
            rows.append(row)
            write(out / "progress.json", rows)
    rank = sorted(
        ARMS,
        key=lambda name: np.mean(
            [row["policy"]["tune_PD"] for row in rows if row["arm"] == name]
        ),
        reverse=True,
    )
    write(
        out / "selection_frozen.json",
        {"ranking": rank, "rows": rows, "HOLD_labels_read": False},
    )
    scoring = read(out / "scoring_source.json")
    if sha(scoring["scoring_path"]) != scoring["scoring_sha256"]:
        raise ValueError("Scoring source changed")
    with np.load(scoring["scoring_path"], allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"], data["ids_hold"])
        truth = z["global_delta_hold"].copy()
    aggregate = []
    for arm in rank:
        group = [row for row in rows if row["arm"] == arm]
        for row in group:
            folder = out / arm / str(row["seed"])
            with np.load(folder / "predictions.npz") as z:
                hold = corr64(z["hold"], truth)
                tune = corr64(z["tune"], data["truth_tune"].cpu().numpy())
            row.update({"hold_PD": float(hold.mean()), "tune_PD": float(tune.mean())})
            np.savez_compressed(folder / "scores.npz", hold=hold, tune=tune)
        aggregate.append(
            {
                "feature_arm": arm,
                "mean_tune_PD": float(np.mean([r["tune_PD"] for r in group])),
                "canonical_hold_PD": next(
                    r["hold_PD"] for r in group if r["seed"] == 123457
                ),
                "mean_hold_PD": float(np.mean([r["hold_PD"] for r in group])),
                "selected_epochs": [r["policy"]["epoch"] for r in group],
            }
        )
    write(
        out / "summary.json",
        {
            "fits": len(rows),
            "aggregate": aggregate,
            "rows": rows,
            "winner_by_TUNE": rank[0],
        },
    )
    print("QUERY_REGIME_SCORED", json.dumps(aggregate), flush=True)


def main() -> None:
    """Dispatch the registered feature study on the original runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original runner required")
    run(args.parent, args.out)


if __name__ == "__main__":
    main()
