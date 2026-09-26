"""Retrain default KL-only Hopfield on authenticated released perturbation splits.

The original test set is developmental history, not the test set for this new
partition. Paper-native normalization equivalence is explicitly not asserted.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.research.architecture_sweep.io import publish, read, sha, write

from .objectives import LossWeights, donor_reference
from .paper_split_audit import audit
from .paper_split_inputs import PARENT, prepare
from .ranking_reversal import correlation
from .study import load_data, predict, run_one
from .teacher_geometry import entropy, teacher

SEEDS = (123457, 123458, 123459)
KEY = "observed_effect_svd64"


def run(out: Path, *, add_omitted: bool = False) -> None:
    """Freeze the protocol, rebuild supervised features and fit all three seeds."""
    kl_reference(read(PARENT / "summary.json"))
    if add_omitted:
        from .paper_train_extension import validate_reference

        validate_reference()
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "protocol.json",
        {
            "source_commit": os.environ["GITHUB_SHA"],
            "run_id": os.environ["GITHUB_RUN_ID"],
            "model": "asymmetric Hopfield KL-only",
            "add_omitted": add_omitted,
            "training_count": 1703 if add_omitted else 733,
            "validation_count": 82,
            "test_count": 272,
            "released_reference_run": "36274213230" if add_omitted else None,
            "key": KEY,
            "teacher": "decoded_effect_pearson",
            "epochs": 180,
            "seeds": list(SEEDS),
            "loss_weights": LossWeights().model_dump(),
            "selection": "released validation only, same existing checkpoint/policy grid",
            "scope": "released TxPert split; count-compatible but uncertified AdaPert membership",
            "assay": "RICO canonical CP10K global-control scoring",
            "old_HOLD_role": "may become new training per explicit benchmark change",
            "new_test_used_for_fitting_or_selection": False,
        },
    )
    audit(out)
    prepare(out / "data", add_omitted=add_omitted)
    if add_omitted:
        from .paper_train_extension import validate_inputs

        validate_inputs(out)
    data = load_data(out / "data")
    legacy = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    refs, contract = teacher(data, "decoded_effect_pearson", entropy(legacy))
    write(out / "teacher_contract.json", contract)
    records = []
    for seed in SEEDS:
        records.append(
            run_one(
                out,
                data,
                KEY,
                seed,
                references=refs,
                output_name="kl_only",
                weights=LossWeights(),
                loss_id="paper-split/default-KL",
            )
        )
        write(out / "progress.json", records)
    write(out / "selections_frozen.json", {"records": records, "test_scored": False})
    score(out)


def kl_reference(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Read Stage 4 aggregate loss_arm, distinct from individual fit-row arm."""
    rows = [r for r in summary["aggregate"] if r["loss_arm"] == "kl_only"]
    if len(rows) != 1:
        raise ValueError("Expected exactly one KL-only reference aggregate")
    return rows


def score(out: Path) -> None:
    """Finalize scores from previously frozen selections without another fit."""
    data = load_data(out / "data")
    records = read(out / "selections_frozen.json")["records"]
    if [r["seed"] for r in records] != list(SEEDS):
        raise ValueError("Missing or unordered completed seeds")
    with np.load(out / "data/test_truth.npz", allow_pickle=False) as z:
        truth = z["truth"].copy()
        np.testing.assert_array_equal(z["ids"], data["ids_hold"])
    for row in records:
        folder = out / "kl_only" / str(row["seed"])
        with np.load(folder / "predictions.npz", allow_pickle=False) as z:
            row["test_PD"] = float(correlation(z["hold"], truth).mean())
            row["validation_PD"] = float(
                correlation(z["tune"], data["truth_tune"].cpu().numpy()).mean()
            )
            np.save(
                folder / "per_perturbation_test_PD.npy", correlation(z["hold"], truth)
            )
    reference = read(PARENT / "summary.json")
    summary = {
        "benchmark": "TxPert released K562 membership on RICO assay",
        "rows": records,
        "canonical_test_PD": records[0]["test_PD"],
        "mean_test_PD": float(np.mean([r["test_PD"] for r in records])),
        "mean_validation_PD": float(np.mean([r["validation_PD"] for r in records])),
        "selected_epochs": [r["policy"]["epoch"] for r in records],
        "original_reference": kl_reference(reference),
        "adapert_author_split_verified": False,
        "native_paper_score_comparable": False,
    }
    if read(out / "protocol.json").get("add_omitted", False):
        summary["benchmark"] = (
            "Released TxPert validation/test plus all omitted RICO training targets"
        )
        summary["training_perturbations"] = 1703
        summary["added_training_perturbations"] = 970
    write(out / "summary.json", summary)
    if read(out / "protocol.json").get("add_omitted", False):
        from .paper_train_extension import compare

        compare(out)
    print("PAPER_SPLIT_SCORED", json.dumps(summary), flush=True)


def verify(out: Path) -> None:
    """Replay frozen selected predictions and publish complete compact provenance."""
    data = load_data(out / "data")
    spec = read(out / "data/spec.json")
    if sha(out / "data/test_truth.npz") != spec["test_truth_sha256"]:
        raise ValueError("Isolated test target changed")
    rows = read(out / "selections_frozen.json")["records"]
    checks = []
    for row in rows:
        folder = out / row["arm"] / str(row["seed"])
        for filename, key in [
            ("checkpoint.pt", "checkpoint_sha256"),
            ("predictions.npz", "predictions_sha256"),
            ("epochs.jsonl", "epochs_sha256"),
        ]:
            if sha(folder / filename) != row[key]:
                raise ValueError("Fit artifact changed: " + filename)
        with (folder / "epochs.jsonl").open() as stream:
            if [json.loads(line)["epoch"] for line in stream] != list(range(181)):
                raise ValueError("Incomplete learning trajectory")
        configure_reproducible_torch(row["seed"], torch.device("cuda"), fast_cuda=False)
        checkpoint = torch.load(
            folder / "checkpoint.pt", map_location="cpu", weights_only=True
        )
        model = HopfieldEncoder(192, 384, 128).cuda()
        model.load_state_dict(checkpoint["state_dict"])
        for split in ("tune", "hold"):
            actual = (
                predict(model, data, data["keys"][KEY], split, checkpoint["policy"])
                .cpu()
                .numpy()
            )
            with np.load(folder / "predictions.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(actual, z[split])
        checks.append({"seed": row["seed"], "prediction_replay_max_abs": 0.0})
    write(
        out / "verified.json",
        {
            "training_run": out.name,
            "completion_run": os.environ["GITHUB_RUN_ID"],
            "completion_code": os.environ["GITHUB_SHA"],
            "fresh_process": True,
            "prediction_matrices": 2 * len(rows),
            "records": checks,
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
        "experiments/response_objective/paper_split_replay/"
        + os.environ["GITHUB_RUN_ID"],
    )
    print("PAPER_SPLIT_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main() -> None:
    """Execute the original-runner-only replay or its independent verification."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify", "complete"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--add-omitted", action="store_true")
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original L4 runner required")
    if args.phase == "complete":
        score(args.out)
        verify(args.out)
    elif args.phase == "run":
        run(args.out, add_omitted=args.add_omitted)
    else:
        verify(args.out)


if __name__ == "__main__":
    main()
