"""Replay KL and two FIT-gradient-calibrated MSE additions on the released split.

Frozen released or expanded inputs and evaluation targets are shared by every arm.
No upstream refits or test-guided choices enter the matched objective comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.research.architecture_sweep.io import publish, read, sha, write

from .objectives import donor_reference
from .prediction_loss import ARMS, KEY_SOURCE, initial_weights
from .ranking_reversal import correlation
from .study import load_data, predict, run_one
from .teacher_geometry import entropy, teacher

SEEDS = (123457, 123458, 123459)
PARENT = Path(
    "/home/machina/rico-controlstate-stopping-experiment/response_objective/36274213230"
)
DATA_SHA = "0c6e10449c3c1badfa901d1bcf9cc6b0ce154bef7785a62010b0927f0ba907cf"


EXPANDED_PARENT = PARENT.parent / "36277943726"
EXPANDED_DATA_SHA = "e1f6d16d198e320821d62e973159ee3c742299cdb981d2bfaa4cf35ddf0684a0"


def validate_axes(data: dict[str, Any], train_count: int = 733) -> None:
    """Require the declared disjoint treated-gene axes and FIT-only donor rows."""
    axes = [data["ids_" + s] for s in ("fit", "tune", "hold")]
    if train_count not in (733, 1703) or [len(x) for x in axes] != [
        train_count,
        82,
        272,
    ]:
        raise ValueError("Input counts do not match the declared frozen cohort")
    if len(set(sum(axes, []))) != train_count + 82 + 272 or "ctrl" in sum(axes, []):
        raise ValueError("Duplicate, overlapping, or control perturbation")
    if data["values"].shape != (train_count, 5000):
        raise ValueError("Donor values must contain exactly the declared FIT rows")
    if "truth_hold" in data or "matched_hold" in data:
        raise ValueError(
            "Test response truth must remain separate from training inputs"
        )


def require_same_checkpoint(old: dict[str, Any], new: dict[str, Any]) -> None:
    """Fail on any change in control selection or trained parameters."""
    if (
        old["policy"] != new["policy"]
        or old["state_dict"].keys() != new["state_dict"].keys()
    ):
        raise ValueError("KL control policy or parameter names changed")
    if any(
        not torch.equal(v, new["state_dict"][k]) for k, v in old["state_dict"].items()
    ):
        raise ValueError("KL control weights changed")


def paired_summary(delta: np.ndarray) -> dict[str, Any]:
    """Bootstrap paired perturbations, conditional on the three fitted seed models."""
    rng = np.random.default_rng(92604)
    samples = rng.integers(0, len(delta), (4000, len(delta)))
    return {
        "mean_delta_PD": float(delta.mean()),
        "median_delta_PD": float(np.median(delta)),
        "improved": int((delta > 0).sum()),
        "n": len(delta),
        "conditional_bootstrap_95": np.quantile(
            delta[samples].mean(1), [0.025, 0.975]
        ).tolist(),
    }


def run(out: Path, *, expanded: bool = False) -> None:
    """Freeze the existing inputs, calibrate on FIT, and execute nine matched fits."""
    parent = EXPANDED_PARENT if expanded else PARENT
    data_sha = EXPANDED_DATA_SHA if expanded else DATA_SHA
    train_count = 1703 if expanded else 733
    spec = read(parent / "data/spec.json")
    if sha(parent / "data/data.pt") != data_sha or spec["dataset_sha256"] != data_sha:
        raise ValueError("Released prepared dataset changed")
    if sha(parent / "summary.json") != read(parent / "verified.json")["summary_sha256"]:
        raise ValueError("Released reference scores are unverified")
    out.mkdir(parents=True, exist_ok=False)
    (out / "data").mkdir()
    for name in ("data.pt", "spec.json", "test_truth.npz", "splits.json"):
        shutil.copy2(parent / "data" / name, out / "data" / name)
    shutil.copy2(parent / "cloud_snapshot.ref.json", out / "parent_cloud.ref.json")
    data = load_data(out / "data")
    validate_axes(data, train_count)
    legacy = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    refs, contract = teacher(data, "decoded_effect_pearson", entropy(legacy))
    if contract != read(parent / "teacher_contract.json"):
        raise ValueError("Teacher no longer matches the frozen KL reference")
    write(out / "teacher_contract.json", contract)
    weights, calibration = initial_weights(data, refs)
    write(out / "loss_contract.json", calibration)
    write(
        out / "protocol.json",
        {
            "source_commit": os.environ["GITHUB_SHA"],
            "run_id": os.environ["GITHUB_RUN_ID"],
            "parent_run": parent.name,
            "dataset_sha256": data_sha,
            "counts": [train_count, 82, 272],
            "seeds": list(SEEDS),
            "epochs": 180,
            "arms": list(ARMS),
            "same_preprocessing_and_donor_bank": True,
            "weight_rule": "initial canonical FIT parameter-gradient ratio 0.1 or 1.0; frozen for all epochs/seeds",
            "weights_transported_numerically_from_1427_split": False,
            "selection": "existing per-seed validation checkpoint/policy grid, then mean validation arm rank",
            "test_access": "score only after all selections are frozen",
            "assay": "RICO canonical CP10K and global-control PD, not native paper-table scores",
        },
    )
    rows = []
    reference_rows = {r["seed"]: r for r in read(parent / "summary.json")["rows"]}
    for arm in ARMS:
        for seed in SEEDS:
            row = run_one(
                out,
                data,
                KEY_SOURCE,
                seed,
                references=refs,
                output_name=arm,
                weights=weights[arm],
                loss_id=f"frozen{train_count}/" + arm,
            )
            if (
                row["initial_parameters_sha256"]
                != reference_rows[seed]["initial_parameters_sha256"]
            ):
                raise ValueError("Paired encoder initialization changed")
            if arm == "kl_only":
                a, b = parent / arm / str(seed), out / arm / str(seed)
                require_same_checkpoint(
                    torch.load(
                        a / "checkpoint.pt", map_location="cpu", weights_only=True
                    ),
                    torch.load(
                        b / "checkpoint.pt", map_location="cpu", weights_only=True
                    ),
                )
                with (
                    np.load(a / "predictions.npz", allow_pickle=False) as old,
                    np.load(b / "predictions.npz", allow_pickle=False) as new,
                ):
                    for split in ("tune", "hold"):
                        np.testing.assert_array_equal(old[split], new[split])
                row["reference_weights_policy_predictions_exact"] = True
            rows.append(row)
            write(out / "progress.json", rows)
    rank = sorted(
        ARMS,
        key=lambda arm: np.mean(
            [r["policy"]["tune_PD"] for r in rows if r["arm"] == arm]
        ),
        reverse=True,
    )
    write(
        out / "selections_frozen.json",
        {"rows": rows, "ranking": rank, "test_scored": False},
    )
    score(out)


def score(out: Path) -> None:
    """Score each frozen arm on the same targets and export paired perturbation changes."""
    data = load_data(out / "data")
    frozen = read(out / "selections_frozen.json")
    rows = frozen["rows"]
    with np.load(out / "data/test_truth.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], data["ids_hold"])
        test = z["truth"].copy()
    truths = {"tune": data["truth_tune"].cpu().numpy(), "hold": test}
    all_scores: dict[str, dict[str, np.ndarray]] = {}
    aggregates = []
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        scores = {s: [] for s in truths}
        for row in group:
            with np.load(
                out / arm / str(row["seed"]) / "predictions.npz", allow_pickle=False
            ) as z:
                for s, truth in truths.items():
                    value = correlation(z[s], truth)
                    row[s + "_PD"] = float(value.mean())
                    scores[s].append(value)
        all_scores[arm] = {s: np.stack(v) for s, v in scores.items()}
        aggregates.append(
            {
                "arm": arm,
                "mean_validation_PD": float(np.mean([r["tune_PD"] for r in group])),
                "canonical_test_PD": group[0]["hold_PD"],
                "mean_test_PD": float(np.mean([r["hold_PD"] for r in group])),
                "test_PD_by_seed": [r["hold_PD"] for r in group],
                "selected_epochs": [r["policy"]["epoch"] for r in group],
            }
        )
    cuts = np.quantile(
        np.linalg.norm(data["truth_fit"].cpu().numpy().astype(np.float64), axis=1),
        [0.25, 0.5, 0.75],
    )
    paired: dict[str, Any] = {}
    csv_rows = []
    for arm in ARMS[1:]:
        paired[arm] = {}
        for s in truths:
            d = (all_scores[arm][s] - all_scores["kl_only"][s]).mean(0)
            paired[arm][s] = paired_summary(d)
            strength = np.linalg.norm(truths[s].astype(np.float64), axis=1)
            bins = np.digitize(strength, cuts)
            paired[arm][s]["strength_quartiles"] = [
                {
                    "n": int((bins == k).sum()),
                    "delta_PD": float(d[bins == k].mean())
                    if (bins == k).any()
                    else None,
                }
                for k in range(4)
            ]
            for i, name in enumerate(data["ids_" + s]):
                csv_rows.append(
                    {
                        "arm": arm,
                        "split": s,
                        "perturbation": name,
                        "KL_PD": float(all_scores["kl_only"][s][:, i].mean()),
                        "KL_MSE_PD": float(all_scores[arm][s][:, i].mean()),
                        "delta_PD": float(d[i]),
                    }
                )
    with (out / "paired_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    write(
        out / "summary.json",
        {
            "aggregate": aggregates,
            "rows": rows,
            "paired": paired,
            "winner_by_validation": frozen["ranking"][0],
            "fits": len(rows),
            "strength_definition": "global delta L2; thresholds on the declared FIT only",
            "strength_thresholds": cuts.tolist(),
            "native_paper_comparability": False,
        },
    )
    print("RELEASED_LOSSES_SCORED", json.dumps(aggregates), flush=True)


def verify(out: Path) -> None:
    """Authenticate complete trajectories, replay predictions, then publish to Viper Cloud."""
    data = load_data(out / "data")
    spec = read(out / "data/spec.json")
    if sha(out / "data/test_truth.npz") != spec["test_truth_sha256"]:
        raise ValueError("Test target checksum changed")
    rows = read(out / "selections_frozen.json")["rows"]
    records = []
    for row in rows:
        folder = out / row["arm"] / str(row["seed"])
        for file, key in [
            ("checkpoint.pt", "checkpoint_sha256"),
            ("predictions.npz", "predictions_sha256"),
            ("epochs.jsonl", "epochs_sha256"),
        ]:
            if sha(folder / file) != row[key]:
                raise ValueError("Artifact changed: " + str(folder / file))
        with (folder / "epochs.jsonl").open() as f:
            if [json.loads(line)["epoch"] for line in f] != list(range(181)):
                raise ValueError("Incomplete epoch ledger")
        configure_reproducible_torch(row["seed"], torch.device("cuda"), fast_cuda=False)
        cp = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
        model = HopfieldEncoder(192, 384, 128).cuda()
        model.load_state_dict(cp["state_dict"])
        with np.load(folder / "predictions.npz", allow_pickle=False) as z:
            for s in ("tune", "hold"):
                np.testing.assert_array_equal(
                    predict(model, data, data["keys"][KEY_SOURCE], s, cp["policy"])
                    .cpu()
                    .numpy(),
                    z[s],
                )
        records.append({"arm": row["arm"], "seed": row["seed"], "replay_max_abs": 0.0})
    write(
        out / "verified.json",
        {
            "fresh_process": True,
            "prediction_matrices": 2 * len(rows),
            "records": records,
            "summary_sha256": sha(out / "summary.json"),
        },
    )
    shutil.copytree(
        Path(__file__).parent,
        out / "code",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copytree("docs/experiments/response_objective", out / "journal")
    ref = publish(
        out,
        "experiments/response_objective/frozen_split_losses/"
        + os.environ["GITHUB_RUN_ID"],
    )
    print("RELEASED_LOSSES_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main() -> None:
    """Run or independently verify the registered original-L4 experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original L4 required")
    if args.phase == "run":
        run(args.out, expanded=args.expanded)
    else:
        verify(args.out)


if __name__ == "__main__":
    main()
