"""Diagnose saved ranking changes without fitting to TUNE or HOLD outcomes.

Shift removal is scored against global truth on both splits. Actual matched truth
is available on TUNE only; HOLD's predicted shift cannot manufacture that truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from scipy.stats import spearmanr

from rico.domain.asymmetric_calibrated import calibrated_weights
from rico.domain.asymmetric_hopfield import views
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.research.architecture_sweep.io import publish, read, sha, write

SEEDS = (123457, 123458, 123459)
ARMS = ("kl_only", "kl_plus_mse_0p1", "kl_plus_mse_1p0")


def correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return row Pearson without mutating either input, accumulating in float64."""
    x = np.asarray(a, np.float64)
    y = np.asarray(b, np.float64)
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    return (x * y).sum(1) / np.maximum(
        np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1e-12
    )


def mse_decomposition(
    pred: np.ndarray, truth: np.ndarray, shift: np.ndarray, matched: np.ndarray
) -> dict[str, np.ndarray]:
    """Split global squared error into matched error, shift error and interaction."""
    p, y, h, v = (np.asarray(x, np.float64) for x in (pred, truth, shift, matched))
    ev = p - h - v
    es = h - (y - v)
    terms = {
        "matched_MSE": (ev**2).mean(1),
        "shift_MSE": (es**2).mean(1),
        "cross_term": 2 * (ev * es).mean(1),
    }
    terms["global_MSE"] = ((p - y) ** 2).mean(1)
    np.testing.assert_allclose(
        terms["global_MSE"],
        terms["matched_MSE"] + terms["shift_MSE"] + terms["cross_term"],
        atol=1e-12,
        rtol=1e-10,
    )
    return terms


def difference_summary(difference: np.ndarray, labels: list[str]) -> dict[str, Any]:
    """Summarize paired changes; uncertainty conditions on the already fitted seeds."""
    d = np.asarray(difference, np.float64)
    draws = np.random.default_rng(92601).integers(0, len(d), (4000, len(d)))
    ordered = np.argsort(d)

    def rows(indices: np.ndarray) -> list[dict[str, Any]]:
        """Name perturbations and their exact additive contribution to the mean."""
        return [
            {
                "perturbation": labels[i],
                "delta_PD": float(d[i]),
                "mean_contribution": float(d[i] / len(d)),
            }
            for i in indices
        ]

    return {
        "n": len(d),
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "improved": int((d > 0).sum()),
        "conditional_paired_bootstrap_95": np.quantile(
            d[draws].mean(1), [0.025, 0.975]
        ).tolist(),
        "worst10": rows(ordered[:10]),
        "best10": rows(ordered[-10:][::-1]),
        "drop_worst5_mean_sensitivity_not_selection": float(
            np.delete(d, ordered[:5]).mean()
        ),
        "drop_largest5_absolute_mean_sensitivity_not_selection": float(
            np.delete(d, np.argsort(abs(d))[-5:]).mean()
        ),
    }


def saved_audit(parent: Path, out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Authenticate the fixed comparison and evaluate each saved prediction surface."""
    spec, summary, verified = (
        read(parent / name) for name in ("spec.json", "summary.json", "verified.json")
    )
    if (
        sha(parent / "data.pt") != spec["dataset_sha256"]
        or sha(parent / "summary.json") != verified["summary_sha256"]
    ):
        raise ValueError("Parent study changed")
    data = torch.load(parent / "data.pt", map_location="cpu", weights_only=True)
    scoring = read(parent / "scoring_source.json")
    if sha(scoring["scoring_path"]) != scoring["scoring_sha256"]:
        raise ValueError("Scoring archive changed")
    archive = np.load(scoring["scoring_path"], allow_pickle=False)
    np.testing.assert_array_equal(archive["response_gene_ids"], data["gene_ids"])
    result: dict[str, Any] = {
        "source_run": spec["run_id"],
        "source_hashes": {},
        "splits": {},
        "HOLD_actual_matched_truth_available": False,
    }
    for row in summary["rows"]:
        folder = parent / row["arm"] / str(row["seed"])
        for filename, field in [
            ("predictions.npz", "predictions_sha256"),
            ("checkpoint.pt", "checkpoint_sha256"),
        ]:
            digest = sha(folder / filename)
            if digest != row[field]:
                raise ValueError("Saved candidate changed")
            result["source_hashes"][str(folder / filename)] = digest
    effect_cuts = np.quantile(
        np.linalg.norm(archive["global_delta_fit"].astype(np.float64), axis=1),
        [0.25, 0.5, 0.75],
    )
    count_cuts = np.quantile(archive["counts_fit"], [0.25, 0.5, 0.75])
    for split in ("tune", "hold"):
        np.testing.assert_array_equal(archive["perts_" + split], data["ids_" + split])
        y = archive["global_delta_" + split].astype(np.float64)
        shift = data["shift_" + split].numpy().astype(np.float64)
        labels = data["ids_" + split]
        per_arm = {}
        scores = {}
        for arm in ARMS:
            measurements: dict[str, list[np.ndarray]] = {}
            for seed in SEEDS:
                with np.load(
                    parent / arm / str(seed) / "predictions.npz", allow_pickle=False
                ) as z:
                    p = z[split].astype(np.float64)
                values = {
                    "global_PD": correlation(p, y),
                    "without_shift_vs_global_PD": correlation(p - shift, y),
                    "predicted_shift_recentered_PD": correlation(p - shift, y - shift),
                    "global_MSE": ((p - y) ** 2).mean(1),
                }
                if split == "tune":
                    matched = data["matched_tune"].numpy()
                    values["actual_matched_PD"] = correlation(p - shift, matched)
                    values["oracle_shift_PD"] = correlation(
                        p - shift + (y - matched), y
                    )
                    values.update(mse_decomposition(p, y, shift, matched))
                for key, value in values.items():
                    measurements.setdefault(key, []).append(value)
            scores[arm] = {
                key: np.mean(value, axis=0) for key, value in measurements.items()
            }
            per_arm[arm] = {
                key: float(value.mean()) for key, value in scores[arm].items()
            }
        record: dict[str, Any] = {
            "scores": per_arm,
            "comparisons": {},
            "shift_only_PD": float(correlation(shift, y).mean()),
        }
        for arm in ARMS[1:]:
            delta = scores[arm]["global_PD"] - scores["kl_only"]["global_PD"]
            no_shift = (
                scores[arm]["without_shift_vs_global_PD"]
                - scores["kl_only"]["without_shift_vs_global_PD"]
            )
            details = difference_summary(delta, labels)
            details["without_shift_delta"] = float(no_shift.mean())
            details["shift_addition_change_in_model_gap"] = float(
                (delta - no_shift).mean()
            )
            covariates = {
                "response_norm": np.linalg.norm(y, axis=1),
                "cell_count": archive["counts_" + split],
                "baseline_PD": scores["kl_only"]["global_PD"],
                "shift_norm": np.linalg.norm(shift, axis=1),
            }
            details["exploratory_spearman"] = {
                key: float(cast(Any, spearmanr(value, delta)).statistic)
                for key, value in covariates.items()
            }
            details["strata"] = {}
            for name, cuts in [
                ("response_norm", effect_cuts),
                ("cell_count", count_cuts),
            ]:
                bins = np.digitize(covariates[name], cuts)
                details["strata"][name] = [
                    {
                        "bin": i,
                        "n": int((bins == i).sum()),
                        "delta_PD": float(delta[bins == i].mean())
                        if (bins == i).any()
                        else None,
                    }
                    for i in range(4)
                ]
            table = []
            for i, label in enumerate(labels):
                item = {
                    "perturbation": label,
                    "delta_PD": float(delta[i]),
                    "delta_before_shift": float(no_shift[i]),
                }
                item.update({key: float(value[i]) for key, value in covariates.items()})
                table.append(item)
            with (out / f"{split}_{arm}_perturbations.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
            record["comparisons"][arm] = details
        result["splits"][split] = record
    result["FIT_defined_strata"] = {
        "response_norm": effect_cuts.tolist(),
        "cell_count": count_cuts.tolist(),
    }
    result["source_hashes"][scoring["scoring_path"]] = scoring["scoring_sha256"]
    result["source_hashes"][str(parent / "data.pt")] = spec["dataset_sha256"]
    archive.close()
    return result, data


@torch.no_grad()
def crossed_policies(parent: Path, data: dict[str, Any], out: Path) -> dict[str, Any]:
    """Cross fixed learned checkpoints with fixed policies; never select on HOLD."""
    records = []
    maximum_replay = 0.0
    truth_file = np.load(
        read(parent / "scoring_source.json")["scoring_path"], allow_pickle=False
    )
    for seed in SEEDS:
        configure_reproducible_torch(seed, torch.device("cuda"), fast_cuda=False)
        checkpoints = {
            arm: torch.load(
                parent / arm / str(seed) / "checkpoint.pt",
                map_location="cpu",
                weights_only=True,
            )
            for arm in ARMS
        }
        policies = {
            "KL_selected": checkpoints["kl_only"]["policy"],
            "MSE_selected": checkpoints["kl_plus_mse_1p0"]["policy"],
        }
        for arm in ARMS:
            model = HopfieldEncoder(192, 384, 128).cuda()
            model.load_state_dict(checkpoints[arm]["state_dict"])
            model.eval()
            keys = model(
                views(
                    data["family_fit"].cuda(),
                    data["keys"]["observed_effect_svd64"].cuda(),
                )
            )
            for split in ("tune", "hold"):
                similarity = model(views(data["family_" + split].cuda())) @ keys.T
                own = (
                    calibrated_weights(similarity, checkpoints[arm]["policy"])
                    @ data["values"].cuda()
                    + data["shift_" + split].cuda()
                )
                with np.load(parent / arm / str(seed) / "predictions.npz") as z:
                    np.testing.assert_array_equal(own.cpu().numpy(), z[split])
                for policy_name, policy in policies.items():
                    predicted = (
                        calibrated_weights(similarity, policy) @ data["values"].cuda()
                        + data["shift_" + split].cuda()
                    )
                    per_row = correlation(
                        predicted.cpu().numpy(), truth_file["global_delta_" + split]
                    )
                    np.save(
                        out / f"crossed_{arm}_{policy_name}_{seed}_{split}.npy", per_row
                    )
                    records.append(
                        {
                            "arm": arm,
                            "policy_source": policy_name,
                            "split": split,
                            "seed": seed,
                            "PD": float(per_row.mean()),
                        }
                    )
    truth_file.close()
    return {
        "rows": records,
        "own_policy_prediction_replay_max_abs": maximum_replay,
        "HOLD_used_for_selection": False,
    }


def run(parent: Path, out: Path) -> None:
    """Write immutable retrospective evidence and a verified cloud publication."""
    out.mkdir(parents=True, exist_ok=False)
    result, data = saved_audit(parent, out)
    result["crossed_policy"] = crossed_policies(parent, data, out)
    result["code_commit"] = os.environ.get("GITHUB_SHA")
    result["run_id"] = os.environ.get("GITHUB_RUN_ID")
    write(out / "diagnosis.json", result)
    shutil.copy2(Path(__file__), out / "analysis_code.py")
    shutil.copytree("docs/experiments/response_objective", out / "journal")
    print("RANKING_DIAGNOSIS", json.dumps(result), flush=True)
    ref = publish(
        out,
        "experiments/response_objective/ranking_reversal/"
        + str(os.environ["GITHUB_RUN_ID"]),
    )
    print("RANKING_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main() -> None:
    """Run the fixed saved-prediction analysis on the authorized runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original runner required")
    run(args.parent, args.out)


if __name__ == "__main__":
    main()
