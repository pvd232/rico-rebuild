"""Retest donor information sources under the exact frozen warmer-softmax stack.

The source-only contrast keeps the numerical loss weights fixed within each split.
Identity-only is a separate source substitution, not an all-zero donor key.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.research.architecture_sweep.io import publish, read, sha, write

from .key_geometry import build_key_geometry
from .objectives import LossWeights, donor_reference
from .paired_finishing_pass import BASE, SPLITS, prepare
from .paper_split_losses import SEEDS, paired_summary, require_same_checkpoint
from .prediction_loss import KEY_SOURCE
from .ranking_reversal import correlation
from .study import array_sha, load_data, predict, run_one
from .teacher_geometry import entropy, teacher
from .validation_search import Candidate, bind, calibrate, references, score

RECEIPT = Path("configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json")
RECEIPT_SHA = "6c0520e2fc1f25f8cf7b0115551ca9713d8fe4943c2ee29d79e3d57018e2345f"
MODES = ("observed_effect", "matched_control", "identity_only")
BUNDLE = (
    BASE.parent
    / "ag_context_pair/36185747873/experiment/incumbent/shared_mil/response_target_bundle.npz"
)
BUNDLE_SHA = "ca774eef180eeb5f906d454adfa09a3a3b37a19b4b569dc95c8bfcdb64845a7c"
MATCHED = BASE / "36277943726/data/matched_targets.npz"
MATCHED_SHA = "1e8ee22eb508112ee62a220b7dce02420d446e14bec3826c5650a676fa657a7d"


def project_controls(means: np.ndarray, decoder: np.ndarray) -> np.ndarray:
    """Apply the historical centered-decoder ridge1e-3 map to actual controls."""
    m, b = np.asarray(means, np.float32), np.asarray(decoder, np.float32)
    if m.ndim != 2 or b.ndim != 2 or m.shape[1] != b.shape[0]:
        raise ValueError("Control means and decoder gene axis must align")
    if not np.isfinite(m).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite control source")
    centered = b - b.mean(axis=0, keepdims=True)
    gram = centered.T @ centered
    projector = np.linalg.solve(
        gram + np.eye(gram.shape[0], dtype=np.float32) * 1e-3, centered.T
    )
    return np.asarray(m @ projector.T, np.float32)


def load_control_source(
    data: dict[str, Any], name: str
) -> tuple[np.ndarray, dict[str, Any]]:
    """Authenticate original coefficients or expanded actual OT control means."""
    nf = len(data["ids_fit"])
    path, expected = (
        (BUNDLE, BUNDLE_SHA) if name == "original" else (MATCHED, MATCHED_SHA)
    )
    if sha(path) != expected:
        raise ValueError("Control source changed")
    with np.load(path, allow_pickle=False) as z:
        if name == "original":
            np.testing.assert_array_equal(z["perts_fit"], data["ids_fit"])
            np.testing.assert_array_equal(z["response_gene_ids"], data["gene_ids"])
            np.testing.assert_array_equal(
                z["response_decoder"], data["decoder"].cpu().numpy()
            )
            np.testing.assert_array_equal(
                z["coefficient_targets_fit"], data["coefficient_fit"].cpu().numpy()
            )
            np.testing.assert_array_equal(
                z["matched_delta_fit"], data["values"].cpu().numpy()
            )
            controls = z["control_coefficients_fit"].copy()
            field = "control_coefficients_fit"
        else:
            np.testing.assert_array_equal(z["ids"][:nf], data["ids_fit"])
            np.testing.assert_array_equal(z["genes"], data["gene_ids"])
            np.testing.assert_array_equal(
                z["values"][:nf], data["values"].cpu().numpy()
            )
            controls = project_controls(
                z["control_means"][:nf], data["decoder"].cpu().numpy()
            )
            field = "control_means[:1703] projected with centered decoder ridge1e-3"
    if (
        controls.shape != tuple(data["coefficient_fit"].shape)
        or not np.isfinite(controls).all()
    ):
        raise ValueError("Invalid control coefficient shape or values")
    return controls, {
        "path": str(path),
        "sha256": expected,
        "field": field,
        "fit_rows_only": True,
        "control_coefficients_sha256": array_sha(controls),
        "source_is_actual_matched_baseline_not_predicted_shift": True,
    }


def source_candidate(preset: dict[str, Any], mode: str) -> Candidate:
    """Keep frozen settings; restore donor identity only for its named comparator."""
    if mode not in MODES:
        raise ValueError("Unknown donor source")
    c = Candidate.model_validate(preset["candidate"])
    if (
        c.settings.training_temperature != 0.065
        or c.mse_ratio != 0.1
        or c.key_geometry != "decoded_white"
        or c.donor_family_scale != 0
    ):
        raise ValueError("Expected frozen warmer-softmax response-only recipe")
    return c.model_copy(
        update={
            "name": mode,
            "donor_family_scale": 1.0 if mode == "identity_only" else 0.0,
        }
    )


def bind_source(
    data: dict[str, Any], c: Candidate, controls: np.ndarray
) -> dict[str, Any]:
    """Change only donor keys; never replace effect targets, teacher or output values."""
    local = bind(data, c)
    if c.name == "matched_control":
        keys, arrays = build_key_geometry(
            controls, data["decoder"].cpu().numpy(), "decoded_white"
        )
        local["keys"] = {KEY_SOURCE: torch.from_numpy(keys).to(data["values"].device)}
        local["key_transform_arrays"] = arrays
    elif c.name == "identity_only":
        local["keys"] = {KEY_SOURCE: torch.zeros_like(data["keys"][KEY_SOURCE])}
        local.pop("key_transform_arrays", None)
    elif c.name != "observed_effect":
        raise ValueError("Source name is not explicit")
    key = local["keys"][KEY_SOURCE]
    local["keys"] = {KEY_SOURCE: key, c.name: key}
    local["donor_key_source"] = c.name
    return local


def check_control(folder: Path, name: str, seed: int, preset: dict[str, Any]) -> None:
    """Require observed-effect arm to reproduce the frozen model bit-for-bit."""
    old = BASE / "36343324983" / name / "training_warmer" / str(seed)
    cp = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    previous = torch.load(old / "checkpoint.pt", map_location="cpu", weights_only=True)
    item = next(r for r in preset["models"] if r["seed"] == seed)
    if sha(old / "checkpoint.pt") != item["checkpoint"]["sha256"]:
        raise ValueError("Frozen reference checkpoint hash changed")
    require_same_checkpoint(previous, cp)
    if (
        cp["loss_weights"] != preset["loss_weights"]
        or cp["training_settings"] != preset["candidate"]["settings"]
    ):
        raise ValueError("Frozen objective or optimizer settings changed")
    with (
        np.load(old / "predictions.npz") as a,
        np.load(folder / "predictions.npz") as b,
    ):
        for s in ("tune", "hold"):
            np.testing.assert_array_equal(a[s], b[s])


def fit_panel(out: Path, name: str, preset: dict[str, Any]) -> dict[str, Any]:
    """Train nine fresh paired fits with the frozen split's exact scalar objective."""
    data = prepare(out, name)
    configure_reproducible_torch(SEEDS[0], torch.device("cuda"), fast_cuda=False)
    controls, source = load_control_source(data, name)
    np.save(out / "control_coefficients_fit.npy", controls, allow_pickle=False)
    write(out / "source_contract.json", source)
    legacy = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    base_refs, contract = teacher(data, "decoded_effect_pearson", entropy(legacy))
    cfg = SPLITS[name]
    if contract != read(BASE / str(cfg["parent"]) / str(cfg["teacher_file"])):
        raise ValueError("Frozen teacher base changed")
    refs = references(data, base_refs, contract["temperature"], 1.4)
    write(
        out / "teacher_contract.json",
        {
            **contract,
            "actual_temperature": contract["temperature"] * 1.4,
            "target_source": "observed_effect_coefficients_decoded",
            "identical_all_arms": True,
        },
    )
    weights = LossWeights.model_validate(preset["loss_weights"])
    rows, ledgers = [], {}
    for mode in MODES:
        c = source_candidate(preset, mode)
        local = bind_source(data, c, controls)
        implied, initial = calibrate(local, refs, c)
        if mode == "observed_effect":
            if not np.isclose(
                implied.matched_gene_mse, weights.matched_gene_mse, rtol=1e-12, atol=0
            ):
                raise ValueError("Frozen baseline gradient calibration changed")
        initial["ratio_recalibrated_weights_NOT_USED"] = initial.pop("weights")
        initial["weights"] = weights.model_dump()
        norms = initial["initial_gradient_norms"]
        initial["actual_initial_MSE_KL_gradient_ratio"] = (
            weights.matched_gene_mse * norms["matched_gene_mse"] / norms["donor_kl"]
        )
        initial["same_numeric_objective_within_split"] = True
        initial["donor_key_source"] = mode
        initial["key_sha256"] = array_sha(local["keys"][KEY_SOURCE].cpu().numpy())
        ledgers[mode] = initial
        write(out / "loss_contract.json", ledgers)
        (out / "key_geometry").mkdir(exist_ok=True)
        np.save(
            out / "key_geometry" / (mode + "_keys.npy"),
            local["keys"][KEY_SOURCE].cpu().numpy(),
            allow_pickle=False,
        )
        if "key_transform_arrays" in local:
            np.savez_compressed(
                out / "key_geometry" / (mode + ".npz"), **local["key_transform_arrays"]
            )
        for seed in SEEDS:
            row = run_one(
                out,
                local,
                mode,
                seed,
                references=refs,
                output_name=mode,
                weights=weights,
                settings=c.settings,
                loss_id="frozen-source-retest/" + name + "/" + mode,
            )
            row["candidate"] = c.model_dump()
            row["donor_key_source"] = mode
            row["source"] = mode
            if mode == "observed_effect":
                check_control(out / mode / str(seed), name, seed, preset)
                row["frozen_control_exact"] = True
            rows.append(row)
            write(out / "progress.json", rows)
        print("SOURCE_ARM_COMPLETE", name, mode, flush=True)
    for seed in SEEDS:
        if (
            len({r["initial_parameters_sha256"] for r in rows if r["seed"] == seed})
            != 1
        ):
            raise ValueError("Initializations not paired")
    means = {
        m: float(np.mean([r["policy"]["tune_PD"] for r in rows if r["arm"] == m]))
        for m in MODES
    }
    result = {
        "rows": rows,
        "ranking": sorted(means, key=lambda m: means[m], reverse=True),
        "mean_validation_scores": means,
        "test_labels_read": False,
        "automatic_promotion": False,
    }
    write(out / "selections_frozen.json", result)
    del data, base_refs, refs, legacy
    gc.collect()
    torch.cuda.empty_cache()
    return {k: v for k, v in result.items() if k != "rows"}


def comparisons(out: Path) -> dict[str, Any]:
    """Report paired test effects plus an untrained uniform-donor null model."""
    data = load_data(out / "data")
    with np.load(out / "data/test_truth.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], data["ids_hold"])
        truths = {"tune": data["truth_tune"].cpu().numpy(), "hold": z["truth"].copy()}
    scores = {}
    records = []
    for mode in MODES:
        scores[mode] = {s: [] for s in truths}
        for seed in SEEDS:
            with np.load(
                out / mode / str(seed) / "predictions.npz", allow_pickle=False
            ) as z:
                for s, truth in truths.items():
                    values = correlation(z[s], truth)
                    scores[mode][s].append(values)
                    records.extend(
                        {
                            "arm": mode,
                            "split": s,
                            "seed": seed,
                            "perturbation": p,
                            "PD": float(v),
                        }
                        for p, v in zip(data["ids_" + s], values, strict=True)
                    )
        scores[mode] = {s: np.stack(v) for s, v in scores[mode].items()}
    paired = {
        m: {
            s: paired_summary((scores[m][s] - scores["observed_effect"][s]).mean(0))
            for s in truths
        }
        for m in MODES[1:]
    }
    null = {}
    mean = data["values"].mean(0, keepdim=True)
    for s, truth in truths.items():
        prediction = (mean + data["shift_" + s]).cpu().numpy()
        null[s + "_PD"] = float(correlation(prediction, truth).mean())
    with (out / "per_perturbation_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    result = {
        "paired": paired,
        "zero_information_uniform_donor_null": null,
        "null_is_analytic_not_trained": True,
        "null_ties_use_all_donors_uniformly_not_arbitrary_topk": True,
    }
    write(out / "paired.json", result)
    return result


def run(out: Path) -> None:
    """Execute the requested three sources on both frozen protocols, eighteen fits."""
    if sha(RECEIPT) != RECEIPT_SHA:
        raise ValueError("Agreed frozen receipt changed")
    accepted = read(RECEIPT)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(RECEIPT, out / "frozen_reference.json")
    write(
        out / "protocol.json",
        {
            "run_id": os.environ["GITHUB_RUN_ID"],
            "source_commit": os.environ["GITHUB_SHA"],
            "reference_receipt_sha256": RECEIPT_SHA,
            "modes": MODES,
            "splits": SPLITS,
            "seeds": SEEDS,
            "fits": 18,
            "updates": 180,
            "single_variable_observed_vs_control": "donor coefficient source and its own FIT-fitted decoded-white SVD64",
            "identity_only": "explicit comparator [0,0,Family64], not frozen no-family architecture",
            "teacher_values_targets_numeric_loss_fixed_within_split": True,
            "query_Family64_unchanged": True,
            "training_temperature": 0.065,
            "shift_scale": 1.0,
            "selection": "existing validation checkpoint/policy grid; display every arm; no promotion based on microscopic rank",
            "test_access": "after both sets of checkpoint choices frozen",
            "current_presets_modified": False,
            "no_partition_migration": "original1427/357/273 and expanded1703/82/272 already cover both validation regimes",
            "assay": "RICO CP10K global-control PD, not native paper preprocessing",
            "cross_protocol_development_exposure": "22 original HOLD perturbations occur in released validation",
        },
    )
    choices = {n: fit_panel(out / n, n, accepted["presets"][n]) for n in SPLITS}
    write(
        out / "selections_frozen.json",
        {"cohorts": choices, "test_labels_read": False, "automatic_promotion": False},
    )
    summaries = {}
    for name in SPLITS:
        score(out / name)
        comparisons(out / name)
        summaries[name] = read(out / name / "summary.json")
    write(
        out / "summary.json",
        {"cohorts": summaries, "fits": 18, "automatic_promotion": False},
    )
    print(
        "SOURCE_RETEST_SCORED",
        json.dumps({n: s["aggregate"] for n, s in summaries.items()}),
        flush=True,
    )


def verify(out: Path) -> None:
    """Replay all trained source variants and their own saved FIT transformations."""
    records = []
    for name in SPLITS:
        folder = out / name
        data = load_data(folder / "data")
        if (
            sha(folder / "data/test_truth.npz")
            != read(folder / "data/spec.json")["test_truth_sha256"]
        ):
            raise ValueError("Test truth changed")
        controls = np.load(folder / "control_coefficients_fit.npy", allow_pickle=False)
        if (
            array_sha(controls)
            != read(folder / "source_contract.json")["control_coefficients_sha256"]
        ):
            raise ValueError("Control coefficients changed")
        for row in read(folder / "selections_frozen.json")["rows"]:
            configure_reproducible_torch(
                row["seed"], torch.device("cuda"), fast_cuda=False
            )
            c = Candidate.model_validate(row["candidate"])
            local = bind_source(data, c, controls)
            np.testing.assert_array_equal(
                local["keys"][KEY_SOURCE].cpu().numpy(),
                np.load(folder / "key_geometry" / (c.name + "_keys.npy")),
            )
            if "key_transform_arrays" in local:
                with np.load(folder / "key_geometry" / (c.name + ".npz")) as z:
                    for k, v in local["key_transform_arrays"].items():
                        np.testing.assert_array_equal(v, z[k])
            run_dir = folder / c.name / str(row["seed"])
            for f, k in (
                ("checkpoint.pt", "checkpoint_sha256"),
                ("predictions.npz", "predictions_sha256"),
                ("epochs.jsonl", "epochs_sha256"),
            ):
                if sha(run_dir / f) != row[k]:
                    raise ValueError("Fit artifact changed")
            with (run_dir / "epochs.jsonl").open() as f:
                if [json.loads(x)["epoch"] for x in f] != list(range(181)):
                    raise ValueError("Incomplete trajectory")
            cp = torch.load(
                run_dir / "checkpoint.pt", map_location="cpu", weights_only=True
            )
            if (
                cp["loss_weights"] != row["loss_weights"]
                or cp["training_settings"] != c.settings.model_dump()
            ):
                raise ValueError("Checkpoint contract changed")
            model = HopfieldEncoder(192, 384, 128).cuda()
            model.load_state_dict(cp["state_dict"])
            with np.load(run_dir / "predictions.npz", allow_pickle=False) as z:
                for s in ("tune", "hold"):
                    np.testing.assert_array_equal(
                        predict(
                            model, local, local["keys"][KEY_SOURCE], s, cp["policy"]
                        )
                        .cpu()
                        .numpy(),
                        z[s],
                    )
            records.append(
                {"cohort": name, "arm": c.name, "seed": row["seed"], "max_abs": 0.0}
            )
            del model
        del data
        gc.collect()
        torch.cuda.empty_cache()
    write(
        out / "verified.json",
        {
            "records": records,
            "prediction_matrices": 2 * len(records),
            "fresh_process": True,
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
        "experiments/response_objective/frozen_source_retest/"
        + os.environ["GITHUB_RUN_ID"],
    )
    print("SOURCE_RETEST_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main() -> None:
    """Run or verify only on the authorized original L4."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original L4 required")
    (run if args.phase == "run" else verify)(args.out)


if __name__ == "__main__":
    main()
