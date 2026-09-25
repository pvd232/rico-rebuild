"""Audit response-coordinate geometry without training or modifying study artifacts.

This CPU-only analysis uses FIT and TUNE responses. Perfect-teacher readouts are
privileged reference predictions, not attainable performance bounds. Bootstrap
intervals condition on the trained seeds and do not estimate model-selection bias.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from rico.research.architecture_sweep.io import read, sha, write
from rico.research.response_objective.objectives import donor_reference, row_correlation


def accuracy(predicted: Tensor, truth: Tensor) -> dict[str, float]:
    """Summarize aggregate response PD and MSE on an aligned gene axis."""
    return {
        "PD": float(row_correlation(predicted, truth).mean()),
        "MSE": float((predicted - truth).square().mean()),
    }


def audit(root: Path) -> dict[str, Any]:
    """Measure metric invariance and paired uncertainty using authenticated outputs."""
    torch.set_num_threads(1)
    spec = read(root / "spec.json")
    if sha(root / "data.pt") != spec["dataset_sha256"]:
        raise ValueError("Dataset changed")
    data = torch.load(root / "data.pt", map_location="cpu", weights_only=True)
    fit = data["coefficient_fit"]
    decoder = data["decoder"]
    centered_decoder = decoder - decoder.mean(0, keepdim=True)
    gram = centered_decoder.T @ centered_decoder
    diagonal = torch.diag(torch.diag(gram))
    signs = torch.ones(fit.shape[1])
    signs[::2] = -1
    original_teacher = donor_reference(fit, fit, True)
    rotated_teacher = donor_reference(fit * signs, fit * signs, True)
    reconstruction = fit @ decoder.T
    rotated = (fit * signs) @ (decoder * signs).T
    result: dict[str, Any] = {
        "parent_run": spec["run_id"],
        "dataset_sha256": spec["dataset_sha256"],
        "decoder_gram_offdiagonal_fraction": float(
            (gram - diagonal).norm() / gram.norm()
        ),
        "decoder_gram_diagonal_range": [
            float(gram.diag().min()),
            float(gram.diag().max()),
        ],
        "simultaneous_sign_flip_decoded_max_abs": float(
            (reconstruction - rotated).abs().max()
        ),
        "coefficient_teacher_sign_flip_mean_row_TV": float(
            (original_teacher - rotated_teacher).abs().sum(1).mean() / 2
        ),
        "reconstruction": {},
        "perfect_teacher_readout": {},
        "paired_intervals": {},
    }
    for split in ("fit", "tune"):
        coefficients = data["coefficient_" + split]
        predicted = coefficients @ decoder.T
        result["reconstruction"][split] = accuracy(predicted, data["matched_" + split])
        teacher = donor_reference(coefficients, fit, split == "fit")
        matched = teacher @ data["values"]
        result["perfect_teacher_readout"][split] = {
            "matched": accuracy(matched, data["matched_" + split]),
            "global": accuracy(
                matched + data["shift_" + split], data["truth_" + split]
            ),
            "entropy": float(-(teacher * teacher.clamp_min(1e-30).log()).sum(1).mean()),
        }
    summary = read(root / "summary.json")
    for source in ("observed_effect_svd64", "identity_only"):
        result["paired_intervals"][source] = {}
        for split in ("tune", "hold"):
            differences = []
            for seed in spec["seeds"]:
                with (
                    np.load(root / source / str(seed) / "scores.npz") as a,
                    np.load(
                        root / "matched_control_svd64" / str(seed) / "scores.npz"
                    ) as b,
                ):
                    differences.append(a[split] - b[split])
            paired = np.asarray(differences).mean(0)
            rng = np.random.default_rng(173791)
            draws = rng.integers(0, len(paired), size=(2000, len(paired)))
            interval = np.quantile(paired[draws].mean(1), [0.025, 0.975])
            result["paired_intervals"][source][split] = {
                "mean_difference": float(paired.mean()),
                "conditional_bootstrap_95": interval.tolist(),
                "per_seed_difference": np.asarray(differences).mean(1).tolist(),
                "resampling_unit": "perturbation; paired across models and averaged over fixed seeds",
            }
    result["aggregate"] = summary["aggregate"]
    return result


def main() -> None:
    """Write a separate analysis receipt without changing its parent study."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root)
    result["analysis_code_sha256"] = sha(Path(__file__))
    write(args.output, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
