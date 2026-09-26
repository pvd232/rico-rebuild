"""Compare expanded training against the same released validation and test targets.

The 970 omitted targets enter training only. No response value determines membership.
All bootstrap intervals condition on the three fitted models and the fixed test set.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.research.architecture_sweep.io import read, sha, write

from .paper_split_inputs import PARENT, scoring_union
from .ranking_reversal import correlation

RELEASED = PARENT.parent / "36274213230"
SEEDS = (123457, 123458, 123459)


def validate_reference() -> None:
    """Require the previously verified default-KL comparator without retraining it."""
    verified = read(RELEASED / "verified.json")
    if sha(RELEASED / "summary.json") != verified["summary_sha256"]:
        raise ValueError("Released baseline summary changed")
    spec = read(RELEASED / "data/spec.json")
    if sha(RELEASED / "data/data.pt") != spec["dataset_sha256"]:
        raise ValueError("Released baseline dataset changed")
    if sha(RELEASED / "data/test_truth.npz") != spec["test_truth_sha256"]:
        raise ValueError("Released baseline test targets changed")
    rows = read(RELEASED / "selections_frozen.json")["records"]
    if [row["seed"] for row in rows] != list(SEEDS):
        raise ValueError("Released baseline seeds differ")
    for row in rows:
        for file, field in (
            ("checkpoint.pt", "checkpoint_sha256"),
            ("predictions.npz", "predictions_sha256"),
        ):
            if sha(RELEASED / "kl_only" / str(row["seed"]) / file) != row[field]:
                raise ValueError("Released baseline artifact changed")


def same_evaluation(new: dict[str, Any], old: dict[str, Any]) -> None:
    """Reject any change to ordered evaluation identities, genes or validation truth."""
    for name in ("ids_tune", "ids_hold", "gene_ids"):
        if new[name] != old[name]:
            raise ValueError("Evaluation axis changed: " + name)
    if not torch.equal(new["truth_tune"], old["truth_tune"]):
        raise ValueError("Validation expression targets changed")
    if set(new["ids_fit"]) & set(new["ids_tune"] + new["ids_hold"]):
        raise ValueError("Evaluation perturbation entered expanded training")
    if any(name in new for name in ("truth_hold", "matched_hold", "coefficient_hold")):
        raise ValueError("Test response entered the model dataset")


def validate_inputs(out: Path) -> dict[str, Any]:
    """Check the intervention and identical target arrays before any Hopfield update."""
    validate_reference()
    new = torch.load(out / "data/data.pt", map_location="cpu", weights_only=True)
    old = torch.load(RELEASED / "data/data.pt", map_location="cpu", weights_only=True)
    same_evaluation(new, old)
    membership = read(out / "data/membership_contract.json")
    added = membership["added_train"]
    if len(added) != 970 or new["ids_fit"] != old["ids_fit"] + added:
        raise ValueError("Expanded TRAIN does not preserve the 733-donor prefix")
    original = scoring_union()
    if set(new["ids_fit"] + new["ids_tune"] + new["ids_hold"]) != set(original["ids"]):
        raise ValueError("An original target was omitted or a new target invented")
    with np.load(out / "data/test_truth.npz", allow_pickle=False) as a:
        with np.load(RELEASED / "data/test_truth.npz", allow_pickle=False) as b:
            for key in ("truth", "ids", "genes"):
                np.testing.assert_array_equal(a[key], b[key])
    record = {
        "counts": {s: len(new["ids_" + s]) for s in ("fit", "tune", "hold")},
        "added_training_perturbations": len(added),
        "validation_test_id_order_and_global_truth_exact": True,
        "no_validation_or_test_donor": True,
        "released_training_prefix_exact": True,
        "reference_run": RELEASED.name,
        "reference_summary_sha256": sha(RELEASED / "summary.json"),
        "reference_dataset_sha256": sha(RELEASED / "data/data.pt"),
    }
    write(out / "evaluation_parity.json", record)
    write(out / "reference_cloud.ref.json", read(RELEASED / "cloud_snapshot.ref.json"))
    return record


def compare(out: Path) -> None:
    """Score a preselected expanded model against the released baseline, perturbation by perturbation."""
    parity = validate_inputs(out)
    current = read(out / "summary.json")
    baseline = read(RELEASED / "summary.json")
    for a, b in zip(current["rows"], baseline["rows"], strict=True):
        if (
            a["seed"] != b["seed"]
            or a["initial_parameters_sha256"] != b["initial_parameters_sha256"]
        ):
            raise ValueError("Paired seeds or initial encoder parameters changed")
    data = torch.load(out / "data/data.pt", map_location="cpu", weights_only=True)
    with np.load(out / "data/test_truth.npz", allow_pickle=False) as z:
        test_truth = z["truth"].copy()
    references = {"tune": data["truth_tune"].numpy(), "hold": test_truth}
    rows = []
    seed_results = []
    deltas = {}
    for split, truth in references.items():
        scores: dict[str, list[np.ndarray]] = {"released": [], "expanded": []}
        for seed in SEEDS:
            for arm, path in (("released", RELEASED), ("expanded", out)):
                with np.load(
                    path / "kl_only" / str(seed) / "predictions.npz", allow_pickle=False
                ) as z:
                    scores[arm].append(correlation(z[split], truth))
            seed_results.append(
                {
                    "split": split,
                    "seed": seed,
                    "released_PD": float(scores["released"][-1].mean()),
                    "expanded_PD": float(scores["expanded"][-1].mean()),
                    "delta_PD": float(
                        (scores["expanded"][-1] - scores["released"][-1]).mean()
                    ),
                }
            )
        old_mean = np.stack(scores["released"]).mean(0)
        new_mean = np.stack(scores["expanded"]).mean(0)
        deltas[split] = new_mean - old_mean
        for i, name in enumerate(data["ids_" + split]):
            rows.append(
                {
                    "split": split,
                    "perturbation": name,
                    "released_PD": float(old_mean[i]),
                    "expanded_PD": float(new_mean[i]),
                    "delta_PD": float(deltas[split][i]),
                }
            )
    with (out / "paired_perturbation_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rng = np.random.default_rng(20260927)
    paired = {}
    for split, delta in deltas.items():
        draws = delta[rng.integers(0, len(delta), size=(4000, len(delta)))].mean(1)
        paired[split] = {
            "mean_delta_PD": float(delta.mean()),
            "median_delta_PD": float(np.median(delta)),
            "improved": int((delta > 0).sum()),
            "perturbations": len(delta),
            "conditional_bootstrap_95": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    canonical = scoring_union()
    lookup = {name: i for i, name in enumerate(canonical["ids"])}
    strengths = np.linalg.norm(canonical["truth"].astype(np.float64), axis=1)
    cuts = read(RELEASED / "split_audit.json")["original_FIT_norm_thresholds"]
    membership = read(out / "data/membership_contract.json")
    cohorts = {
        "released_train": data["ids_fit"][:733],
        "added_train": membership["added_train"],
        "expanded_train": data["ids_fit"],
        "validation": data["ids_tune"],
        "test": data["ids_hold"],
    }
    cohort_stats = {}
    for name, ids in cohorts.items():
        indices = [lookup[x] for x in ids]
        norm = strengths[indices]
        cohort_stats[name] = {
            "perturbations": len(ids),
            "cells": int(canonical["counts"][indices].sum()),
            "response_norm_quantiles": np.quantile(
                norm, [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
            "strength_quartile_counts": np.bincount(
                np.digitize(norm, cuts), minlength=4
            ).tolist(),
        }
    result = {
        "comparison": "733 versus 1703 TRAIN; identical released 82 VAL and 272 TEST",
        "parity": parity,
        "cohorts": cohort_stats,
        "baseline": {
            k: baseline[k]
            for k in (
                "mean_validation_PD",
                "canonical_test_PD",
                "mean_test_PD",
                "selected_epochs",
            )
        },
        "expanded": {
            k: current[k]
            for k in (
                "mean_validation_PD",
                "canonical_test_PD",
                "mean_test_PD",
                "selected_epochs",
            )
        },
        "seed_results": seed_results,
        "paired": paired,
        "canonical_test_delta_PD": current["canonical_test_PD"]
        - baseline["canonical_test_PD"],
        "mean_test_delta_PD": current["mean_test_PD"] - baseline["mean_test_PD"],
        "same_model_seeds_budget_and_selection_grid": True,
        "supervised_preprocessing_refitted_on_expanded_train": True,
        "bootstrap_scope": "paired perturbations; seed-averaged scores; conditional on fixed fitted models",
        "assay_scope": "both use RICO CP10K canonical cells/global-control PD, not native paper preprocessing",
        "reported_scales_are_descriptive_not_selection_inputs": True,
    }
    np.testing.assert_allclose(
        result["mean_test_delta_PD"],
        paired["hold"]["mean_delta_PD"],
        atol=1e-12,
        rtol=0,
    )
    write(out / "expanded_comparison.json", result)
    print("EXPANDED_TRAIN_COMPARISON", json.dumps(result), flush=True)
