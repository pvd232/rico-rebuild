"""Calibrate only the existing predicted gene-shift scale using fixed validation.

The parent architecture, trained parameters, donors and retrieval policies stay
fixed. A common scalar is selected by three-seed mean validation, never test.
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

from .paper_split_losses import EXPANDED_PARENT, SEEDS
from .ranking_reversal import correlation
from .retrieval import calibrated_weights
from .study import forward_trace, load_data
from .validation_search import Candidate, bind

SCALES = (1.0, 0.75, 1.25, 0.5, 1.5, 0.25, 2.0, 0.0)


def add_shift(matched: torch.Tensor, shift: torch.Tensor, scale: float) -> torch.Tensor:
    """Preserve exact baseline arithmetic at one; leave donor patterns unchanged."""
    if matched.shape != shift.shape or not np.isfinite(scale) or scale < 0:
        raise ValueError("Finite nonnegative scale and aligned gene tensors required")
    return matched + shift if scale == 1 else matched + scale * shift


def select_scale(scores: np.ndarray) -> int:
    """Choose by mean validation only; ordered exact ties favor baseline scale one."""
    if scores.shape != (len(SCALES), len(SEEDS)) or not np.isfinite(scores).all():
        raise ValueError("Need one finite validation score per scale and seed")
    return int(scores.mean(axis=1).argmax())


def parent_path(run_id: str) -> Path:
    """Accept only an explicit numeric run identity within the experiment root."""
    if not run_id.isdigit():
        raise ValueError("Parent run must be numeric")
    return EXPANDED_PARENT.parent / run_id


@torch.no_grad()
def components(parent: Path, summary: dict[str, Any], split: str) -> list[torch.Tensor]:
    """Recreate the validation-selected parent's matched-response predictions."""
    data = load_data(parent / "data")
    winner = summary["winner_by_validation"]
    rows = [r for r in summary["rows"] if r["arm"] == winner]
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Parent must provide the same three ordered seeds")
    result = []
    for row in rows:
        candidate = Candidate.model_validate(row["candidate"])
        local = bind(data, candidate)
        configure_reproducible_torch(row["seed"], torch.device("cuda"), fast_cuda=False)
        folder = parent / winner / str(row["seed"])
        if sha(folder / "checkpoint.pt") != row["checkpoint_sha256"]:
            raise ValueError("Parent checkpoint changed")
        cp = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
        model = HopfieldEncoder(
            192, candidate.settings.hidden_dim, candidate.settings.latent_dim
        ).cuda()
        model.load_state_dict(cp["state_dict"])
        sim, _ = forward_trace(
            model, local, local["keys"]["observed_effect_svd64"], split
        )
        matched = calibrated_weights(sim, cp["policy"]) @ local["values"]
        with np.load(folder / "predictions.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(
                add_shift(matched, local["shift_" + split], 1).cpu().numpy(), z[split]
            )
        result.append(matched)
    return result


def execute(out: Path, parent_run: str, replay: bool = False) -> None:
    """Freeze the common scalar before reading test targets and verify exact replay."""
    parent = parent_path(parent_run)
    summary = read(parent / "summary.json")
    if sha(parent / "summary.json") != read(parent / "verified.json")["summary_sha256"]:
        raise ValueError("Parent results must be verified")
    data = load_data(parent / "data")
    if [len(data["ids_" + s]) for s in ("fit", "tune", "hold")] != [1703, 82, 272]:
        raise ValueError("Changed benchmark membership")
    if not replay:
        out.mkdir(parents=True, exist_ok=False)
        write(
            out / "protocol.json",
            {
                "parent_run": parent_run,
                "parent_summary_sha256": sha(parent / "summary.json"),
                "parent_arm": summary["winner_by_validation"],
                "scales": SCALES,
                "source_commit": os.environ["GITHUB_SHA"],
                "selection": "common scalar maximizing three-seed mean over all 82 validation targets",
                "weights_retrained": False,
                "counts": [1703, 82, 272],
            },
        )
    validation = components(parent, summary, "tune")
    target = data["truth_tune"].cpu().numpy()
    scores = np.asarray(
        [
            [
                float(
                    correlation(
                        add_shift(v, data["shift_tune"], beta).cpu().numpy(), target
                    ).mean()
                )
                for v in validation
            ]
            for beta in SCALES
        ]
    )
    beta = SCALES[select_scale(scores)]
    selection = {
        "shift_scale": beta,
        "validation_curve": [
            {"scale": b, "scores": row.tolist(), "mean": float(row.mean())}
            for b, row in zip(SCALES, scores, strict=True)
        ],
        "test_truth_read": False,
    }
    if replay:
        if selection != read(out / "selections_frozen.json"):
            raise ValueError("Validation selection failed exact replay")
    else:
        write(out / "selections_frozen.json", selection)
    test = components(parent, summary, "hold")
    test_path = parent / "data/test_truth.npz"
    if sha(test_path) != read(parent / "data/spec.json")["test_truth_sha256"]:
        raise ValueError("Test targets changed")
    with np.load(test_path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], data["ids_hold"])
        test_truth = z["truth"].copy()
    rows = []
    for seed, val, hold in zip(SEEDS, validation, test, strict=True):
        predictions = {
            s: add_shift(x, data["shift_" + s], beta).cpu().numpy()
            for s, x in (("tune", val), ("hold", hold))
        }
        path = out / f"predictions_{seed}.npz"
        if replay:
            with np.load(path, allow_pickle=False) as saved:
                for s in predictions:
                    np.testing.assert_array_equal(predictions[s], saved[s])
        else:
            np.savez_compressed(path, allow_pickle=False, **predictions)
        rows.append(
            {
                "seed": seed,
                "validation_PD": float(correlation(predictions["tune"], target).mean()),
                "test_PD": float(correlation(predictions["hold"], test_truth).mean()),
                "predictions_sha256": sha(path),
            }
        )
    report = {
        "parent_run": parent_run,
        "parent_arm": summary["winner_by_validation"],
        "shift_scale": beta,
        "mean_validation_PD": float(np.mean([r["validation_PD"] for r in rows])),
        "canonical_test_PD": rows[0]["test_PD"],
        "mean_test_PD": float(np.mean([r["test_PD"] for r in rows])),
        "rows": rows,
        "baseline": summary["aggregate"][0],
        "selection_uses_test": False,
    }
    if replay:
        if report != read(out / "summary.json"):
            raise ValueError("Summary changed on replay")
        write(
            out / "verified.json",
            {
                "fresh_process": True,
                "prediction_matrices": 6,
                "max_abs_error": 0.0,
                "summary_sha256": sha(out / "summary.json"),
            },
        )
        shutil.copy2(parent / "cloud_snapshot.ref.json", out / "parent_cloud.ref.json")
        shutil.copy2(Path(__file__), out / "readout_calibration.py")
        shutil.copytree("docs/experiments/response_objective", out / "journal")
        ref = publish(
            out,
            "experiments/response_objective/readout_calibration/"
            + os.environ["GITHUB_RUN_ID"],
        )
        print("READOUT_PINNED", json.dumps(ref["snapshot"]), flush=True)
    else:
        write(out / "summary.json", report)
        print("READOUT_SCORED", json.dumps(report), flush=True)


def main() -> None:
    """Run or independently replay on the original L4."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--parent-run", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original L4 required")
    execute(args.out, args.parent_run, replay=args.phase == "verify")


if __name__ == "__main__":
    main()
