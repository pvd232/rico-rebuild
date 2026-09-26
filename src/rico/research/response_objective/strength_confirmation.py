"""Test the response-strength trade-off on disjoint, fresh within-FIT folds.

All response-supervised transformations are refitted on inner training rows.
The shift is zero by design; this is component confirmation, not a production fit.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from rico.config import ResponseProgramBankConfig
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.domain.response_programs import _fit_response_programs
from rico.experiments import direct_mil_1500_clean_recovery as base
from rico.priors.family64 import (
    Family64Config,
    _direct_svd64_coefficient_targets,
    _grouped_ridge_predictions,
)
from rico.research.architecture_sweep.io import publish, read, sha, write

from .crossfit import raw_sources
from .objectives import donor_reference
from .prediction_loss import initial_weights
from .ranking_reversal import correlation, difference_summary
from .study import key_projection, predict, run_one
from .teacher_geometry import entropy, teacher

ARMS = ("kl_only", "kl_plus_mse_1p0")
SEED = 123457


def partitions(n: int) -> list[dict[str, np.ndarray]]:
    """Assign each original FIT perturbation to exactly one confirmation fold."""
    order = np.random.default_rng(9262601).permutation(n)
    assignments = np.empty(n, dtype=np.int64)
    assignments[order] = np.arange(n) % 3
    result = []
    for fold in range(3):
        pool = np.flatnonzero(assignments != fold)
        pool = np.random.default_rng(9262701 + fold).permutation(pool)
        dev_count = round(0.2 * len(pool))
        result.append(
            {
                "fit": np.sort(pool[dev_count:]),
                "tune": np.sort(pool[:dev_count]),
                "hold": np.flatnonzero(assignments == fold),
            }
        )
    return result


def fitted_features(
    raw: np.ndarray,
    matched: np.ndarray,
    rows: dict[str, np.ndarray],
    widths: dict[str, int],
    device: Literal["cpu", "cuda"] = "cuda",
) -> dict[str, Any]:
    """Fit decoder, effect coordinates, two SVDs and grouped ridge on training only."""
    train = rows["fit"]
    query = np.concatenate((rows["tune"], rows["hold"]))
    bank = _fit_response_programs(
        matched[train], ResponseProgramBankConfig(refit_scope="fit_only"), device=device
    )
    decoder = torch.as_tensor(bank.programs, device=device)
    centered = decoder - decoder.mean(0, keepdim=True)
    projector = centered @ torch.linalg.solve(
        centered.T @ centered + 0.001 * torch.eye(210, device=device),
        torch.eye(210, device=device),
    )
    coefficients = {
        s: (torch.as_tensor(matched[rows[s]], device=device) @ projector).cpu().numpy()
        for s in ("fit", "tune")
    }
    xfit, xquery = base._clean_standardize(raw[train], raw[query], widths)
    target = _direct_svd64_coefficient_targets(
        {"fit": coefficients["fit"]}, 64, whiten=True, refit_scope="fit_only"
    )
    config = Family64Config(
        source_names=tuple(widths),
        penalties={k: 0.125 if k == "ppi_spectral" else 1.0 for k in widths},
        ridge_scale=100000.0,
        dimensions=64,
        target_mode="direct_whiten_svd64",
        refit_scope="fit_only",
        compute_device=device,
    )
    prediction = _grouped_ridge_predictions(
        {"fit": xfit, "query": xquery}, target, widths, config
    )
    mean = prediction["fit"].mean(0, keepdims=True)
    scale = np.maximum(prediction["fit"].std(0, keepdims=True), 1e-6)
    family_fit = np.asarray(1.4 * (prediction["fit"] - mean) / scale, np.float32)
    family_query = np.asarray(1.4 * (prediction["query"] - mean) / scale, np.float32)
    key, key_transform = key_projection(coefficients["fit"])
    nt = len(rows["tune"])
    return {
        "family_fit": family_fit,
        "family_tune": family_query[:nt],
        "family_hold": family_query[nt:],
        "coefficient_fit": coefficients["fit"],
        "coefficient_tune": coefficients["tune"],
        "key": key,
        "decoder": bank.programs,
        "response_projection": projector.cpu().numpy(),
        "key_basis": key_transform["basis"],
        "key_mean": key_transform["mean"],
        "key_scale": key_transform["scale"],
        "family_mean": mean,
        "family_scale": scale,
    }


def prepare_fold(
    original: dict[str, Any],
    raw: np.ndarray,
    widths: dict[str, int],
    rows: dict[str, np.ndarray],
    folder: Path,
) -> dict[str, Any]:
    """Prepare training and inner validation; confirmation responses are not retained."""
    features = fitted_features(raw, original["matched_fit"].numpy(), rows, widths)
    np.savez_compressed(folder / "feature_transforms.npz", **features)
    data: dict[str, Any] = {
        "decoder": torch.from_numpy(features["decoder"]),
        "keys": {"observed_effect_svd64": torch.from_numpy(features["key"])},
        "policies": {str(SEED): {"topk": 600, "regime": "adaptive_moderate"}},
        "gene_ids": original["gene_ids"],
    }
    for s, indices in rows.items():
        data["family_" + s] = torch.from_numpy(features["family_" + s])
        data["ids_" + s] = [original["ids_fit"][i] for i in indices]
        data["shift_" + s] = torch.zeros(len(indices), original["values"].shape[1])
        if s != "hold":
            data["coefficient_" + s] = torch.from_numpy(features["coefficient_" + s])
            data["matched_" + s] = original["matched_fit"][indices].clone()
            data["truth_" + s] = original["truth_fit"][indices].clone()
    data["values"] = data["matched_fit"]
    torch.save(data, folder / "data.pt")
    return data


def on_cuda(data: dict[str, Any]) -> dict[str, Any]:
    """Move only the declared tensorized dataset to the execution device."""
    result = {
        key: value.cuda() if isinstance(value, torch.Tensor) else value
        for key, value in data.items()
    }
    result["keys"] = {key: value.cuda() for key, value in data["keys"].items()}
    return result


def run(parent: Path, out: Path) -> None:
    """Train six paired fits; freeze all selections before scoring confirmation folds."""
    spec = read(parent / "spec.json")
    if sha(parent / "data.pt") != spec["dataset_sha256"]:
        raise ValueError("Parent data changed")
    out.mkdir(parents=True, exist_ok=False)
    original = torch.load(parent / "data.pt", map_location="cpu", weights_only=True)
    raw, widths, sources = raw_sources(
        base.EXP / "direct_mil_1500_clean_recovery", original
    )
    n = len(original["ids_fit"])
    raw = raw[:n]
    assignments = partitions(n)
    records = []
    fold_specs = []
    write(
        out / "protocol.json",
        {
            "code_commit": os.environ["GITHUB_SHA"],
            "parent_sha256": spec["dataset_sha256"],
            "run_id": os.environ["GITHUB_RUN_ID"],
            "source_hashes": sources,
            "scope": "zero-shift nested partitions inside original FIT",
            "inner_training_fits_response_preprocessing": True,
            "epochs": 180,
            "arms": list(ARMS),
            "benchmark_HOLD_responses_used": False,
            "folds": [{s: v.tolist() for s, v in rows.items()} for rows in assignments],
        },
    )
    for fold, rows in enumerate(assignments):
        folder = out / f"fold_{fold}"
        folder.mkdir()
        configure_reproducible_torch(SEED, torch.device("cuda"), fast_cuda=False)
        data = on_cuda(prepare_fold(original, raw, widths, rows, folder))
        reference = donor_reference(
            data["coefficient_fit"], data["coefficient_fit"], True
        )
        references, contract = teacher(
            data, "decoded_effect_pearson", entropy(reference)
        )
        weights, calibration = initial_weights(data, references)
        info = {
            "fold": fold,
            "dataset_sha256": sha(folder / "data.pt"),
            "teacher": contract,
            "loss_calibration": calibration,
            "train_n": len(rows["fit"]),
            "inner_validation_n": len(rows["tune"]),
            "confirmation_n": len(rows["hold"]),
        }
        write(folder / "spec.json", info)
        fold_specs.append(info)
        for arm in ARMS:
            record = run_one(
                folder,
                data,
                "observed_effect_svd64",
                SEED,
                references=references,
                output_name=arm,
                weights=weights[arm],
                loss_id="strength-confirmation/" + arm,
            )
            record["fold"] = fold
            records.append(record)
            write(out / "progress.json", records)
        if (
            len({r["initial_parameters_sha256"] for r in records if r["fold"] == fold})
            != 1
        ):
            raise ValueError("Paired initializations differ")
    write(
        out / "selections_frozen.json",
        {"records": records, "confirmation_scored": False},
    )
    observations = []
    aggregate = []
    for fold, rows in enumerate(assignments):
        folder = out / f"fold_{fold}"
        indices = rows["hold"]
        y = original["truth_fit"][indices].numpy().astype(np.float64)
        v = original["matched_fit"][indices].numpy().astype(np.float64)
        cuts = np.quantile(
            np.linalg.norm(
                original["truth_fit"][rows["fit"]].numpy().astype(np.float64), axis=1
            ),
            [0.25, 0.5, 0.75],
        )
        bins = np.digitize(np.linalg.norm(y, axis=1), cuts)
        scores = {}
        norms = {}
        for arm in ARMS:
            with np.load(folder / arm / str(SEED) / "predictions.npz") as z:
                p = z["hold"].astype(np.float64)
            scores[arm] = {
                "global_zero_shift": correlation(p, y),
                "actual_matched": correlation(p, v),
                "oracle_shift": correlation(p + y - v, y),
            }
            norms[arm] = np.linalg.norm(p - p.mean(1, keepdims=True), axis=1)
        delta = (
            scores[ARMS[1]]["global_zero_shift"] - scores[ARMS[0]]["global_zero_shift"]
        )
        aggregate.append(
            {
                "fold": fold,
                "thresholds": cuts.tolist(),
                "scores": {
                    arm: {
                        metric: float(value.mean()) for metric, value in score.items()
                    }
                    for arm, score in scores.items()
                },
                "strata": [
                    {
                        "bin": i,
                        "n": int((bins == i).sum()),
                        "delta_PD": float(delta[bins == i].mean()),
                    }
                    for i in range(4)
                ],
            }
        )
        for local, index in enumerate(indices):
            observations.append(
                {
                    "perturbation": original["ids_fit"][index],
                    "fold": fold,
                    "bin": int(bins[local]),
                    "delta_global_PD": float(delta[local]),
                    "delta_matched_PD": float(
                        scores[ARMS[1]]["actual_matched"][local]
                        - scores[ARMS[0]]["actual_matched"][local]
                    ),
                    "prediction_norm_ratio": float(
                        norms[ARMS[1]][local] / max(norms[ARMS[0]][local], 1e-12)
                    ),
                }
            )
    summary = {
        "folds": aggregate,
        "observations": observations,
        "fold_specs": fold_specs,
        "fits": len(records),
        "scope": "original FIT confirmation only; no benchmark HOLD score",
        "overall": difference_summary(
            np.asarray([r["delta_global_PD"] for r in observations]),
            [r["perturbation"] for r in observations],
        ),
    }
    summary["strata"] = [
        {
            "bin": i,
            "n": sum(r["bin"] == i for r in observations),
            "mean_delta_PD": float(
                np.mean([r["delta_global_PD"] for r in observations if r["bin"] == i])
            ),
        }
        for i in range(4)
    ]
    weak = np.asarray([r["delta_global_PD"] for r in observations if r["bin"] == 0])
    strong = np.asarray([r["delta_global_PD"] for r in observations if r["bin"] >= 2])
    rng = np.random.default_rng(9262801)
    draws = weak[rng.integers(0, len(weak), (4000, len(weak)))].mean(1)
    draws -= strong[rng.integers(0, len(strong), (4000, len(strong)))].mean(1)
    summary["registered_strength_contrast"] = {
        "weak_mean_delta": float(weak.mean()),
        "strong_mean_delta": float(strong.mean()),
        "weak_minus_strong": float(weak.mean() - strong.mean()),
        "conditional_bootstrap_95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "opposite_group_signs": bool(weak.mean() > 0 and strong.mean() < 0),
    }
    write(out / "summary.json", summary)
    print(
        "STRENGTH_CONFIRMATION",
        json.dumps({k: v for k, v in summary.items() if k != "observations"}),
        flush=True,
    )


def verify(out: Path) -> None:
    """Replay all inner-validation/confirmation predictions in a fresh process."""
    selected = read(out / "selections_frozen.json")["records"]
    checks = []
    for row in selected:
        folder = out / f"fold_{row['fold']}"
        if sha(folder / "data.pt") != read(folder / "spec.json")["dataset_sha256"]:
            raise ValueError("Fold dataset changed")
        data = on_cuda(
            torch.load(folder / "data.pt", map_location="cpu", weights_only=True)
        )
        candidate = folder / row["arm"] / str(SEED)
        for file, field in [
            ("checkpoint.pt", "checkpoint_sha256"),
            ("predictions.npz", "predictions_sha256"),
            ("epochs.jsonl", "epochs_sha256"),
        ]:
            if sha(candidate / file) != row[field]:
                raise ValueError("Fit artifact changed")
        with (candidate / "epochs.jsonl").open() as stream:
            if [json.loads(line)["epoch"] for line in stream] != list(range(181)):
                raise ValueError("Missing trajectory states")
        configure_reproducible_torch(SEED, torch.device("cuda"), fast_cuda=False)
        cp = torch.load(
            candidate / "checkpoint.pt", map_location="cpu", weights_only=True
        )
        model = HopfieldEncoder(192, 384, 128).cuda()
        model.load_state_dict(cp["state_dict"])
        for split in ("tune", "hold"):
            actual = (
                predict(
                    model,
                    data,
                    data["keys"]["observed_effect_svd64"],
                    split,
                    cp["policy"],
                )
                .cpu()
                .numpy()
            )
            with np.load(candidate / "predictions.npz") as z:
                np.testing.assert_array_equal(actual, z[split])
        checks.append({"fold": row["fold"], "arm": row["arm"], "replay_max_abs": 0.0})
    write(
        out / "verified.json",
        {
            "predictions": 2 * len(checks),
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
        "experiments/response_objective/strength_confirmation/"
        + str(os.environ["GITHUB_RUN_ID"]),
    )
    print("CONFIRMATION_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main() -> None:
    """Run or verify only the registered zero-shift confirmation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original runner required")
    if args.phase == "run":
        if args.parent is None:
            parser.error("--parent is required")
        run(args.parent, args.out)
    else:
        verify(args.out)


if __name__ == "__main__":
    main()
