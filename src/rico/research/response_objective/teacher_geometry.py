"""Compare three teacher geometries with observed-effect keys and matched entropy.

Only the FIT-derived teacher distribution changes. Key transforms, scalar loss
weights, measured response values, initialization, and budget remain fixed.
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
from torch import Tensor
from torch.nn import functional as F

from rico.domain.hopfield.model import configure_reproducible_torch
from rico.research.architecture_sweep.io import read, sha, write
from rico.research.matched_identity.inputs import SEEDS
from rico.research.matched_identity.runner import corr64
from rico.research.response_objective.objectives import donor_reference
from rico.research.response_objective.study import load_data, run_one

KINDS = ("coefficient_pearson", "decoded_effect_pearson", "measured_effect_pearson")
KEY_SOURCE = "observed_effect_svd64"


def entropy(probability: Tensor) -> float:
    """Return mean categorical entropy over the donor axis in natural-log units."""
    return float(-(probability * probability.clamp_min(1e-30).log()).sum(1).mean())


def probabilities(similarity: Tensor, temperature: float, self_exclude: bool) -> Tensor:
    """Apply a fixed temperature, excluding FIT self donors before normalization."""
    logits = similarity / temperature
    if self_exclude:
        logits = logits.clone()
        logits.fill_diagonal_(-1e9)
        selected = torch.topk(logits, k=len(logits) - 1, dim=1)
        return torch.zeros_like(logits).scatter(
            1, selected.indices, selected.values.softmax(1)
        )
    return logits.softmax(1)


def matching_temperature(similarity: Tensor, target_entropy: float) -> float:
    """Calibrate mean FIT teacher entropy by a bounded deterministic scalar search."""
    low, high = 0.0001, 2.0
    if (
        not entropy(probabilities(similarity, low, True))
        <= target_entropy
        <= entropy(probabilities(similarity, high, True))
    ):
        raise ValueError("FIT entropy is outside the declared temperature bracket")
    for _ in range(32):
        middle = (low * high) ** 0.5
        if entropy(probabilities(similarity, middle, True)) < target_entropy:
            low = middle
        else:
            high = middle
    temperature = (low * high) ** 0.5
    if (
        abs(entropy(probabilities(similarity, temperature, True)) - target_entropy)
        > 1e-5
    ):
        raise ValueError("FIT entropy calibration did not reach tolerance")
    return temperature


@torch.no_grad()
def teacher(
    data: dict[str, Any], kind: str, target_entropy: float
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Construct detached FIT/TUNE references, with no TUNE-fitted transformation."""
    if kind not in KINDS:
        raise ValueError("Unregistered teacher geometry")
    if kind == "coefficient_pearson":
        references = {
            split: donor_reference(
                data["coefficient_" + split], data["coefficient_fit"], split == "fit"
            )
            for split in ("fit", "tune")
        }
        temperature = 0.043
    else:
        profiles = {}
        for split in ("fit", "tune"):
            if kind == "decoded_effect_pearson":
                profile = data["coefficient_" + split] @ data["decoder"].T
            else:
                profile = data["matched_" + split]
            profiles[split] = F.normalize(
                profile - profile.mean(1, keepdim=True), dim=1
            )
        fit_similarity = profiles["fit"] @ profiles["fit"].T
        temperature = matching_temperature(fit_similarity, target_entropy)
        references = {
            "fit": probabilities(fit_similarity, temperature, True),
            "tune": probabilities(
                profiles["tune"] @ profiles["fit"].T, temperature, False
            ),
        }
    contract = {
        "teacher": kind,
        "temperature": temperature,
        "target_FIT_entropy": target_entropy,
        "actual_FIT_entropy": entropy(references["fit"]),
        "TUNE_entropy": entropy(references["tune"]),
        "temperature_fit_rows_only": True,
        "key_source": KEY_SOURCE,
        "loss_id": "response-loss-v1/" + kind,
    }
    return references, contract


def run(parent: Path, out: Path) -> None:
    """Run the preregistered geometry stage after validating the preceding study."""
    parent_spec = read(parent / "spec.json")
    verified = read(parent / "verified.json")
    if (
        verified["prediction_matrices"] != 18
        or sha(parent / "data.pt") != parent_spec["dataset_sha256"]
    ):
        raise ValueError("Stage 1 must be verified first")
    out.mkdir(parents=True, exist_ok=False)
    for name in (
        "data.pt",
        "scoring_source.json",
        "key_contracts.json",
        "observed_effect_svd64_transform.npz",
    ):
        shutil.copy2(parent / name, out / name)
    shutil.copy2(parent / "cloud_snapshot.ref.json", out / "parent_cloud.ref.json")
    spec = {
        **parent_spec,
        "stage": "stage2",
        "schema": "rico.response-objective.stage2.v1",
        "run_id": os.environ["GITHUB_RUN_ID"],
        "code_commit": os.environ["GITHUB_SHA"],
        "teacher_geometries": list(KINDS),
        "key_sources": [KEY_SOURCE],
        "parent_run": parent_spec["run_id"],
        "intervention": "teacher similarity at matched mean FIT entropy",
        "loss_id": "response-loss-v1",
    }
    write(out / "spec.json", spec)
    shutil.copytree(
        Path(__file__).parent,
        out / "code",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copytree(Path("docs/experiments/response_objective"), out / "journal")
    data = load_data(out)
    configure_reproducible_torch(123457, torch.device("cuda"), fast_cuda=False)
    original = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    target_entropy = entropy(original)
    rows = []
    contracts = []
    for kind in KINDS:
        references, contract = teacher(data, kind, target_entropy)
        contracts.append(contract)
        write(out / "teacher_contracts.json", contracts)
        for seed in SEEDS:
            row = run_one(
                out,
                data,
                KEY_SOURCE,
                seed,
                references=references,
                output_name=kind,
                loss_id=contract["loss_id"],
            )
            row["teacher_contract"] = contract
            if kind == "coefficient_pearson":
                old = torch.load(
                    parent / KEY_SOURCE / str(seed) / "checkpoint.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                new = torch.load(
                    out / kind / str(seed) / "checkpoint.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                if old["policy"] != new["policy"] or not all(
                    torch.equal(old["state_dict"][key], value)
                    for key, value in new["state_dict"].items()
                ):
                    raise ValueError(
                        "Teacher-stage baseline does not reproduce Stage 1"
                    )
                row["stage1_selected_weights_and_policy_exact"] = True
            rows.append(row)
            write(out / "progress.json", rows)
    ranking = sorted(
        KINDS,
        key=lambda kind: np.mean(
            [r["policy"]["tune_PD"] for r in rows if r["arm"] == kind]
        ),
        reverse=True,
    )
    write(
        out / "selection_frozen.json",
        {"rows": rows, "ranking": ranking, "HOLD_labels_read": False},
    )
    scoring = read(out / "scoring_source.json")
    if sha(scoring["scoring_path"]) != scoring["scoring_sha256"]:
        raise ValueError("Scoring source changed")
    with np.load(scoring["scoring_path"], allow_pickle=False) as archive:
        truth = archive["global_delta_hold"].copy()
        np.testing.assert_array_equal(archive["perts_hold"], data["ids_hold"])
    aggregate = []
    for kind in ranking:
        group = [row for row in rows if row["arm"] == kind]
        for row in group:
            folder = out / kind / str(row["seed"])
            with np.load(folder / "predictions.npz") as predictions:
                hold = corr64(predictions["hold"], truth)
                tune = corr64(predictions["tune"], data["truth_tune"].cpu().numpy())
            row.update({"hold_PD": float(hold.mean()), "tune_PD": float(tune.mean())})
            np.savez_compressed(folder / "scores.npz", hold=hold, tune=tune)
        canonical = next(row for row in group if row["seed"] == 123457)
        aggregate.append(
            {
                "teacher": kind,
                "mean_tune_PD": float(np.mean([r["tune_PD"] for r in group])),
                "canonical_hold_PD": canonical["hold_PD"],
                "mean_hold_PD": float(np.mean([r["hold_PD"] for r in group])),
                "selected_epochs": [r["policy"]["epoch"] for r in group],
            }
        )
    write(
        out / "summary.json",
        {
            "fits": len(rows),
            "aggregate": aggregate,
            "rows": rows,
            "winner_by_TUNE": ranking[0],
        },
    )
    print("TEACHER_GEOMETRY_SCORED", json.dumps(aggregate), flush=True)


def main() -> None:
    """Run only the registered second stage on the explicitly allowed runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original runner required")
    run(args.parent, args.out)


if __name__ == "__main__":
    main()
