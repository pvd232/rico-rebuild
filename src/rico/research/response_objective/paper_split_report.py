"""Compare frozen split replays on a common unseen cohort and export memberships.

No training, checkpoint selection, response weighting or inference rule changes.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.experiments import direct_mil_1500_clean_recovery as base
from rico.research.architecture_sweep.io import publish, read, sha, write

from .paper_split_audit import NATIVE
from .paper_split_inputs import MANIFEST, PARENT, scoring_union
from .ranking_reversal import correlation


def shared_rows(
    left: list[str], right: list[str]
) -> tuple[list[str], list[int], list[int]]:
    """Join unique test identities without response-dependent filtering."""
    if len(set(left)) != len(left) or len(set(right)) != len(right):
        raise ValueError("Nonunique perturbation identifiers")
    common = sorted(set(left) & set(right))
    if not common:
        raise ValueError("No shared unseen perturbations")
    lmap, rmap = ({x: i for i, x in enumerate(ids)} for ids in (left, right))
    return common, [lmap[x] for x in common], [rmap[x] for x in common]


def run(parent: Path, out: Path) -> None:
    """Analyze frozen predictions only; preserve the parent experiment unchanged."""
    verified, cloud = (
        read(parent / "verified.json"),
        read(parent / "cloud_snapshot.ref.json"),
    )
    if not cloud["all_cloud_files_verified"] or verified["prediction_matrices"] != 6:
        raise ValueError("Parent replay has not finished verification")
    if sha(parent / "summary.json") != verified["summary_sha256"]:
        raise ValueError("Parent score changed")
    out.mkdir(parents=True, exist_ok=False)
    for folder, filename in [(PARENT, "data.pt"), (parent / "data", "data.pt")]:
        if sha(folder / filename) != read(folder / "spec.json")["dataset_sha256"]:
            raise ValueError("Dataset changed after training")
    original_pickle = NATIVE / "splits/train_test_split.pkl"
    if (
        sha(original_pickle)
        != "d05a0fe13bf24a4892a54ed8840d67c0a8322456e8a7ba50625b3ab0dd6f464c"
    ):
        raise ValueError("Published pickle checksum changed")
    decoded = pickle.loads(original_pickle.read_bytes())
    if {key: list(value) for key, value in decoded.items()} != read(MANIFEST):
        raise ValueError("JSON does not match original author split order")
    new_data = torch.load(
        parent / "data/data.pt", map_location="cpu", weights_only=True
    )
    old_data = torch.load(PARENT / "data.pt", map_location="cpu", weights_only=True)
    common, old_rows, new_rows = shared_rows(old_data["ids_hold"], new_data["ids_hold"])
    if len(common) != 79:
        raise ValueError("Shared test cohort differs from the membership audit")
    truth = scoring_union()
    target_rows = {name: i for i, name in enumerate(truth["ids"])}
    y = truth["truth"][[target_rows[name] for name in common]]
    np.testing.assert_array_equal(old_data["gene_ids"], new_data["gene_ids"])
    old_summary, new_summary = (
        read(PARENT / "summary.json"),
        read(parent / "summary.json"),
    )
    rows = []
    details = {}
    for seed in (123457, 123458, 123459):
        old_record = next(
            r
            for r in old_summary["rows"]
            if r["arm"] == "kl_only" and r["seed"] == seed
        )
        new_record = next(r for r in new_summary["rows"] if r["seed"] == seed)
        paths = [
            PARENT / "kl_only" / str(seed) / "predictions.npz",
            parent / "kl_only" / str(seed) / "predictions.npz",
        ]
        for path, record in zip(paths, [old_record, new_record], strict=True):
            if sha(path) != record["predictions_sha256"]:
                raise ValueError("Frozen predictions changed")
        with np.load(paths[0], allow_pickle=False) as z:
            old_pd = correlation(z["hold"][old_rows], y)
        with np.load(paths[1], allow_pickle=False) as z:
            new_pd = correlation(z["hold"][new_rows], y)
        rows.append(
            {
                "seed": seed,
                "original_test_common_PD": float(old_pd.mean()),
                "released_test_common_PD": float(new_pd.mean()),
                "delta_PD": float((new_pd - old_pd).mean()),
            }
        )
        details[str(seed) + "_original"] = old_pd
        details[str(seed) + "_released"] = new_pd
    np.savez_compressed(
        out / "common_test_scores.npz",
        allow_pickle=False,
        ids=np.asarray(common),
        **details,
    )
    audit = read(parent / "split_audit.json")
    role_maps = {
        name: {gene: role for role, ids in groups.items() for gene in ids}
        for name, groups in audit["split_memberships"].items()
    }
    count_map = dict(zip(truth["ids"], truth["counts"], strict=True))
    with (out / "perturbation_memberships.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["perturbation", "original_split", "released_split", "canonical_cells"]
        )
        for gene in sorted(role_maps["original"]):
            writer.writerow(
                [
                    gene,
                    role_maps["original"][gene],
                    role_maps["released"].get(gene, "excluded"),
                    int(count_map[gene]),
                ]
            )
    result: dict[str, Any] = {
        "parent_run": parent.name,
        "parent_snapshot": cloud["snapshot"],
        "canonical_assay_only": True,
        "common_test_n": len(common),
        "common_test_ids": common,
        "common_test_rows": rows,
        "common_test_mean": {
            key: float(np.mean([r[key] for r in rows]))
            for key in (
                "original_test_common_PD",
                "released_test_common_PD",
                "delta_PD",
            )
        },
        "source_commit": os.environ["GITHUB_SHA"],
        "test_used_for_selection": False,
        "paper_split_scores": new_summary,
        "split_audit": audit,
    }
    result["original_pickle_matches_json_including_order"] = True
    shutil.copy2(parent / "cloud_snapshot.ref.json", out / "parent_cloud.ref.json")
    shutil.copy2(Path(__file__), out / "analysis_code.py")
    result["training_mean_baselines"] = {}
    for name, data in [("original", old_data), ("released", new_data)]:
        mean = data["truth_fit"].numpy().astype(np.float64).mean(0, keepdims=True)
        result["training_mean_baselines"][name] = {}
        for split in ("tune", "hold"):
            ids = data["ids_" + split]
            target = truth["truth"][[target_rows[x] for x in ids]]
            result["training_mean_baselines"][name][split] = float(
                correlation(np.broadcast_to(mean, target.shape), target).mean()
            )
    write(out / "comparison.json", result)
    print("PAPER_COMMON_TEST", json.dumps(result["common_test_mean"]), flush=True)
    print(
        "PAPER_MEAN_BASELINES",
        json.dumps(result["training_mean_baselines"]),
        flush=True,
    )
    ref = publish(
        out,
        "experiments/response_objective/paper_split_report/"
        + os.environ["GITHUB_RUN_ID"],
    )
    print("PAPER_REPORT_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main() -> None:
    """Bind a numerical parent run ID to immutable local and cloud artifacts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-run", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (
        not args.parent_run.isdigit()
        or os.environ.get("RUNNER_NAME") != "mantra-rico-l4"
    ):
        raise ValueError("Original runner and numerical parent run required")
    run(base.EXP / "response_objective" / args.parent_run, args.out)


if __name__ == "__main__":
    main()
