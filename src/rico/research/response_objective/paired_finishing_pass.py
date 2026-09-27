"""Close the aligned Hopfield search with five recipes on two frozen splits.

Train only on each FIT bank. Freeze both validation rankings before reading either
new test target array. This is a bounded developmental comparison, not a fresh
external benchmark: prior cross-protocol validation/test exposure is recorded.
"""

from __future__ import annotations

import argparse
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

from .objectives import donor_reference
from .original_split_final import original_inputs
from .paper_split_losses import (
    SEEDS,
    paired_summary,
    require_same_checkpoint,
    validate_axes,
)
from .prediction_loss import KEY_SOURCE
from .ranking_reversal import correlation
from .study import array_sha, load_data, predict, run_one
from .teacher_geometry import entropy, teacher
from .validation_search import Candidate, bind, calibrate, references, score

BASE = Path("/home/machina/rico-controlstate-stopping-experiment/response_objective")
SPLITS = {
    "original": {
        "parent": "36295144375",
        "data_sha": "24b7cb9486f2485c4951e3abec396206c3f35a5fdb144af103da160f228b16ba",
        "teacher_file": "base_teacher_contract.json",
        "counts": [1427, 357, 273],
        "incumbent": "provenance/response_objective/original_split_final/accepted.json",
    },
    "expanded": {
        "parent": "36277943726",
        "data_sha": "e1f6d16d198e320821d62e973159ee3c742299cdb981d2bfaa4cf35ddf0684a0",
        "teacher_file": "teacher_contract.json",
        "counts": [1703, 82, 272],
        "incumbent": "provenance/response_objective/expanded_validation_search/winner/winner.json",
    },
}


def candidates() -> tuple[Candidate, ...]:
    """Hold architecture fixed; each alternative changes exactly one training lever."""
    baseline = Candidate(
        name="baseline",
        donor_family_scale=0,
        key_geometry="decoded_white",
        teacher_multiplier=1.4,
        mse_ratio=0.1,
    )
    return (
        baseline,
        baseline.model_copy(update={"name": "mse_half", "mse_ratio": 0.05}),
        baseline.model_copy(update={"name": "mse_double", "mse_ratio": 0.2}),
        baseline.model_copy(
            update={"name": "teacher_less_soft", "teacher_multiplier": 1.2}
        ),
        baseline.model_copy(
            update={
                "name": "training_warmer",
                "settings": baseline.settings.model_copy(
                    update={"training_temperature": 0.065}
                ),
            }
        ),
    )


def incumbent(name: str) -> dict[str, Any]:
    """Read the existing preset's validation criterion, not its historical test score."""
    path = Path(str(SPLITS[name]["incumbent"]))
    obj = read(path)
    metric = (
        obj["metrics"]["mean_validation_PD"]
        if name == "original"
        else obj["mean_validation_PD"]
    )
    return {
        "path": str(path),
        "sha256": sha(path),
        "mean_validation_PD": metric,
        "shift_scale": obj["shift_scale"],
    }


def choose_replacement(means: dict[str, float], prior: float) -> dict[str, Any]:
    """Choose by validation only; retain the pinned preset on ties or regression."""
    if not means or not np.isfinite([prior, *means.values()]).all():
        raise ValueError("Finite validation scores required")
    ranked = sorted(means, key=lambda k: means[k], reverse=True)
    winner = ranked[0]
    return {
        "ranking": ranked,
        "panel_winner": winner,
        "replace_incumbent": means[winner] > prior + 1e-10,
        "incumbent_validation_PD": prior,
        "panel_winner_validation_PD": means[winner],
    }


def prepare(out: Path, name: str) -> dict[str, Any]:
    """Authenticate and copy the exact prepared inputs without refitting producers."""
    cfg = SPLITS[name]
    parent = BASE / str(cfg["parent"])
    spec = read(parent / "data/spec.json")
    if (
        sha(parent / "data/data.pt") != cfg["data_sha"]
        or spec["dataset_sha256"] != cfg["data_sha"]
    ):
        raise ValueError("Frozen input hash changed: " + name)
    if sha(parent / "summary.json") != read(parent / "verified.json")["summary_sha256"]:
        raise ValueError("Parent summary is not authenticated")
    if sha(parent / "data/test_truth.npz") != spec["test_truth_sha256"]:
        raise ValueError("Isolated test target bytes changed")
    if not read(parent / "cloud_snapshot.ref.json")["all_cloud_files_verified"]:
        raise ValueError("Parent cloud receipt is unverified")
    (out / "data").mkdir(parents=True, exist_ok=False)
    for file in ("data.pt", "spec.json", "test_truth.npz"):
        shutil.copy2(parent / "data" / file, out / "data" / file)
    shutil.copy2(parent / "cloud_snapshot.ref.json", out / "parent_cloud.ref.json")
    data = load_data(out / "data")
    if name == "original":
        original_inputs(data)
    else:
        validate_axes(data, 1703)
    return data


def check_original_control(out: Path, seed: int) -> None:
    """Require bitwise parity with the user-adopted original aligned_mse checkpoint."""
    old = BASE / "36295144375/aligned_mse" / str(seed)
    new = out / "baseline" / str(seed)
    require_same_checkpoint(
        torch.load(old / "checkpoint.pt", map_location="cpu", weights_only=True),
        torch.load(new / "checkpoint.pt", map_location="cpu", weights_only=True),
    )
    with (
        np.load(old / "predictions.npz", allow_pickle=False) as a,
        np.load(new / "predictions.npz", allow_pickle=False) as b,
    ):
        for split in ("tune", "hold"):
            np.testing.assert_array_equal(a[split], b[split])


def fit_panel(out: Path, name: str) -> dict[str, Any]:
    """Train all fifteen paired fits and persist validation-only model selection."""
    data = prepare(out, name)
    configure_reproducible_torch(SEEDS[0], torch.device("cuda"), fast_cuda=False)
    legacy = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    base_refs, contract = teacher(data, "decoded_effect_pearson", entropy(legacy))
    cfg = SPLITS[name]
    if contract != read(BASE / str(cfg["parent"]) / str(cfg["teacher_file"])):
        raise ValueError("Base teacher differs from its frozen producer")
    write(out / "base_teacher_contract.json", contract)
    rows: list[dict[str, Any]] = []
    calibrations: dict[str, Any] = {}
    for c in candidates():
        local = bind(data, c)
        refs = references(
            local, base_refs, contract["temperature"], c.teacher_multiplier
        )
        weights, record = calibrate(local, refs, c)
        record["teacher_temperature"] = contract["temperature"] * c.teacher_multiplier
        record["key_sha256"] = array_sha(local["keys"][KEY_SOURCE].cpu().numpy())
        calibrations[c.name] = record
        write(out / "loss_calibration.json", calibrations)
        (out / "key_geometry").mkdir(exist_ok=True)
        np.savez_compressed(
            out / "key_geometry" / (c.name + ".npz"), **local["key_transform_arrays"]
        )
        for seed in SEEDS:
            row = run_one(
                out,
                local,
                KEY_SOURCE,
                seed,
                references=refs,
                output_name=c.name,
                weights=weights,
                settings=c.settings,
                loss_id="paired-finishing-pass/" + name + "/" + c.name,
            )
            row["candidate"] = c.model_dump()
            if c.name == "baseline" and name == "original":
                check_original_control(out, seed)
                row["accepted_control_bitwise_exact"] = True
            with np.load(
                out / c.name / str(seed) / "predictions.npz", allow_pickle=False
            ) as z:
                row["validation_PD"] = float(
                    correlation(z["tune"], data["truth_tune"].cpu().numpy()).mean()
                )
            rows.append(row)
            write(out / "progress.json", rows)
        print(
            "FINISHING_CANDIDATE_COMPLETE",
            name,
            c.name,
            float(np.mean([r["validation_PD"] for r in rows if r["arm"] == c.name])),
            flush=True,
        )
    for seed in SEEDS:
        if (
            len({r["initial_parameters_sha256"] for r in rows if r["seed"] == seed})
            != 1
        ):
            raise ValueError("Initialization no longer paired across candidate recipes")
    means = {
        c.name: float(np.mean([r["validation_PD"] for r in rows if r["arm"] == c.name]))
        for c in candidates()
    }
    prior = incumbent(name)
    decision = choose_replacement(means, prior["mean_validation_PD"])
    frozen = {
        "rows": rows,
        **decision,
        "mean_validation_scores": means,
        "incumbent": prior,
        "test_labels_read": False,
        "shift_scale_all_candidates": 1.0,
    }
    write(out / "selections_frozen.json", frozen)
    del data, base_refs, legacy
    gc.collect()
    torch.cuda.empty_cache()
    return {k: v for k, v in frozen.items() if k != "rows"}


def comparisons(out: Path) -> dict[str, Any]:
    """Report all paired outcomes only after the two-cohort selection barrier."""
    data = load_data(out / "data")
    with np.load(out / "data/test_truth.npz", allow_pickle=False) as z:
        truths = {"tune": data["truth_tune"].cpu().numpy(), "hold": z["truth"].copy()}
    scores: dict[str, dict[str, np.ndarray]] = {}
    for c in candidates():
        scores[c.name] = {}
        for split, truth in truths.items():
            values = []
            for seed in SEEDS:
                with np.load(
                    out / c.name / str(seed) / "predictions.npz", allow_pickle=False
                ) as z:
                    values.append(correlation(z[split], truth))
            scores[c.name][split] = np.stack(values)
    result = {
        c.name: {
            s: paired_summary((scores[c.name][s] - scores["baseline"][s]).mean(0))
            for s in truths
        }
        for c in candidates()
    }
    write(out / "paired.json", result)
    return result


def run(out: Path) -> None:
    """Execute exactly thirty fits, freeze both choices, then read new test labels."""
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "protocol.json",
        {
            "source_commit": os.environ["GITHUB_SHA"],
            "run_id": os.environ["GITHUB_RUN_ID"],
            "candidates": [c.model_dump() for c in candidates()],
            "splits": SPLITS,
            "seeds": list(SEEDS),
            "updates": 180,
            "fits": 30,
            "architecture": "query [0,0,F64]; donor [0,decoded-white observed-effect R64,0]",
            "all_candidate_shift_scales": 1.0,
            "input_producers_and_splits_frozen": True,
            "selection": "separate mean validation per split; retain prior preset if better; no test-based acceptance",
            "new_test_labels_access": "only after BOTH validation selections are frozen",
            "weight_calibration": "canonical epoch-zero FIT gradient ratio per candidate and split, then fixed",
            "stopping_rule": "five recipes per split; no new candidates or scalar calibration after outcomes",
            "prior_cross_protocol_exposure": "developmental; 22 original HOLD genes were released validation",
            "assay": "RICO CP10K/global-control; released memberships, not native paper-table preprocessing",
        },
    )
    decisions = {name: fit_panel(out / name, name) for name in SPLITS}
    write(
        out / "selections_frozen.json",
        {"cohorts": decisions, "new_test_labels_read": False},
    )
    result = {}
    for name in SPLITS:
        score(out / name)
        comparisons(out / name)
        result[name] = {
            "decision": decisions[name],
            "aggregate": read(out / name / "summary.json")["aggregate"],
        }
    write(
        out / "summary.json",
        {"cohorts": result, "fits": 30, "candidate_generation_closed": True},
    )
    print("PAIRED_FINISHING_SCORED", json.dumps(result), flush=True)


def verify(out: Path) -> None:
    """Replay every selected prediction, check contracts, then publish all evidence."""
    protocol = read(out / "protocol.json")
    if protocol["candidates"] != [c.model_dump() for c in candidates()]:
        raise ValueError("Registered candidate definitions changed")
    records = []
    for name in SPLITS:
        folder = out / name
        data = load_data(folder / "data")
        spec = read(folder / "data/spec.json")
        if (
            sha(folder / "data/data.pt") != SPLITS[name]["data_sha"]
            or sha(folder / "data/test_truth.npz") != spec["test_truth_sha256"]
        ):
            raise ValueError("Input tensors or target archive changed")
        frozen = read(folder / "selections_frozen.json")
        for row in frozen["rows"]:
            c = Candidate.model_validate(row["candidate"])
            local = bind(data, c)
            fit = folder / c.name / str(row["seed"])
            for filename, field in [
                ("checkpoint.pt", "checkpoint_sha256"),
                ("predictions.npz", "predictions_sha256"),
                ("epochs.jsonl", "epochs_sha256"),
            ]:
                if sha(fit / filename) != row[field]:
                    raise ValueError("Fit artifact changed: " + str(fit / filename))
            with (fit / "epochs.jsonl").open() as stream:
                if [json.loads(line)["epoch"] for line in stream] != list(range(181)):
                    raise ValueError("Incomplete epoch ledger")
            with np.load(
                folder / "key_geometry" / (c.name + ".npz"), allow_pickle=False
            ) as z:
                for key, value in local["key_transform_arrays"].items():
                    np.testing.assert_array_equal(z[key], value)
            configure_reproducible_torch(
                row["seed"], torch.device("cuda"), fast_cuda=False
            )
            model = HopfieldEncoder(192, 384, 128).cuda()
            cp = torch.load(
                fit / "checkpoint.pt", map_location="cpu", weights_only=True
            )
            if (
                cp["loss_weights"] != row["loss_weights"]
                or cp["training_settings"] != c.settings.model_dump()
            ):
                raise ValueError("Checkpoint training contract changed")
            model.load_state_dict(cp["state_dict"])
            with np.load(fit / "predictions.npz", allow_pickle=False) as z:
                for split in ("tune", "hold"):
                    actual = (
                        predict(
                            model, local, local["keys"][KEY_SOURCE], split, cp["policy"]
                        )
                        .cpu()
                        .numpy()
                    )
                    np.testing.assert_array_equal(actual, z[split])
            records.append(
                {"cohort": name, "arm": c.name, "seed": row["seed"], "max_abs": 0.0}
            )
            del model
        old_summary = sha(folder / "summary.json")
        score(folder)
        if sha(folder / "summary.json") != old_summary:
            raise ValueError("Recomputed scores changed")
        del data
        gc.collect()
        torch.cuda.empty_cache()
    if len(records) != 30:
        raise ValueError("Expected exactly thirty complete fitted models")
    write(
        out / "verified.json",
        {
            "fresh_process": True,
            "prediction_matrices": 60,
            "records": records,
            "summary_sha256": sha(out / "summary.json"),
            "both_selections_frozen_sha256": sha(out / "selections_frozen.json"),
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
        "experiments/response_objective/paired_finishing_pass/"
        + os.environ["GITHUB_RUN_ID"],
    )
    print("PAIRED_FINISHING_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main() -> None:
    """Run or verify the bounded final panel on the original authorized L4."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original L4 required")
    (run if args.phase == "run" else verify)(args.out)


if __name__ == "__main__":
    main()
