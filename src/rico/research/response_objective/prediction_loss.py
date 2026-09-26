"""Compare a single decoded MSE term after selecting the query-feature regime."""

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
from rico.research.architecture_sweep.io import read, sha, write
from rico.research.matched_identity.inputs import SEEDS
from rico.research.matched_identity.runner import corr64

from .objectives import LossWeights, donor_reference, loss_terms
from .study import feature_arm, forward_trace, load_data, run_one
from .teacher_geometry import entropy, teacher

ARMS = ("kl_only", "kl_plus_mse_0p1", "kl_plus_mse_1p0")
KEY_SOURCE = "observed_effect_svd64"
TEACHER = "decoded_effect_pearson"


def initial_weights(
    data: dict[str, Any], references: dict[str, torch.Tensor]
) -> tuple[dict[str, LossWeights], dict[str, Any]]:
    """Set two MSE weights from canonical initialization and FIT gradients only."""
    configure_reproducible_torch(123457, torch.device("cuda"), fast_cuda=False)
    model = HopfieldEncoder(192, 384, 128).cuda()
    local = feature_arm(data, "kl_only")
    similarity, _ = forward_trace(model, local, data["keys"][KEY_SOURCE], "fit")
    terms, _, _ = loss_terms(
        similarity, references["fit"], local, "fit", data["policies"]["123457"]
    )
    norms = {}
    for name in ("donor_kl", "matched_gene_mse"):
        gradient = torch.autograd.grad(
            terms[name], tuple(model.parameters()), retain_graph=True
        )
        norm = torch.cat([value.flatten() for value in gradient]).norm()
        if not bool(torch.isfinite(norm)) or float(norm) <= 0:
            raise ValueError("Invalid initial loss gradient: " + name)
        norms[name] = float(norm)
    ratio = norms["donor_kl"] / norms["matched_gene_mse"]
    weights = {
        "kl_only": LossWeights(),
        "kl_plus_mse_0p1": LossWeights(matched_gene_mse=0.1 * ratio),
        "kl_plus_mse_1p0": LossWeights(matched_gene_mse=ratio),
    }
    record = {
        "calibration_split": "fit",
        "calibration_seed": 123457,
        "calibration_epoch": 0,
        "initial_parameter_gradient_norms": norms,
        "weights_by_arm": {name: value.model_dump() for name, value in weights.items()},
        "TUNE_used_for_weights": False,
        "fixed_across_epochs_and_seeds": True,
        "active_new_term": "mean((softmax(S/.041) @ matched_delta_fit - matched_delta_query)^2)",
    }
    return weights, record


def run(parent: Path, out: Path) -> None:
    """Freeze FIT-calibrated loss weights and train nine matched objective candidates."""
    parent_spec = read(parent / "spec.json")
    if sha(parent / "summary.json") != read(parent / "verified.json")["summary_sha256"]:
        raise ValueError("Unverified teacher-geometry parent")
    out.mkdir(parents=True, exist_ok=False)
    configure_reproducible_torch(123457, torch.device("cuda"), fast_cuda=False)
    data = load_data(parent)
    selected_feature = read(parent / "summary.json")["winner_by_TUNE"]
    feature = data["query_family_by_arm"][selected_feature].cpu()
    features = {name: feature.clone() for name in ARMS}
    cpu = torch.load(parent / "data.pt", map_location="cpu", weights_only=True)
    cpu["query_family_by_arm"] = features
    torch.save(cpu, out / "data.pt")
    for name in (
        "scoring_source.json",
        "key_contracts.json",
        "observed_effect_svd64_transform.npz",
    ):
        shutil.copy2(parent / name, out / name)
    shutil.copy2(parent / "cloud_snapshot.ref.json", out / "parent_cloud.ref.json")
    spec = {
        **parent_spec,
        "stage": "stage4",
        "schema": "rico.response-objective.stage4.v1",
        "run_id": os.environ["GITHUB_RUN_ID"],
        "code_commit": os.environ["GITHUB_SHA"],
        "parent_run": parent_spec["run_id"],
        "dataset_sha256": sha(out / "data.pt"),
        "arms": list(ARMS),
        "teacher_geometries": [TEACHER],
        "loss_id": "response-loss-v2/matched_gene_mse",
        "intervention": "add matched-gene MSE at fixed initial FIT gradient ratios",
        "selected_query_feature": selected_feature,
        "not_full_upstream_crossfit": True,
    }
    write(out / "spec.json", spec)
    shutil.copytree(
        Path(__file__).parent,
        out / "code",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copytree(Path("docs/experiments/response_objective"), out / "journal")
    data = load_data(out)
    original = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    references, contract = teacher(data, TEACHER, entropy(original))
    write(out / "teacher_contract.json", contract)
    weights_by_arm, calibration = initial_weights(data, references)
    write(out / "loss_contract.json", calibration)
    spec["weights_by_arm"] = {
        name: weights.model_dump() for name, weights in weights_by_arm.items()
    }
    spec.pop("weights", None)
    write(out / "spec.json", spec)
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            row = run_one(
                out,
                data,
                KEY_SOURCE,
                seed,
                references=references,
                output_name=arm,
                loss_id="response-loss-v2/" + arm,
                weights=weights_by_arm[arm],
            )
            row["query_feature_arm"] = selected_feature
            if arm == "kl_only":
                old = torch.load(
                    parent / selected_feature / str(seed) / "checkpoint.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                new = torch.load(
                    out / arm / str(seed) / "checkpoint.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                if old["policy"] != new["policy"] or any(
                    not torch.equal(value, new["state_dict"][name])
                    for name, value in old["state_dict"].items()
                ):
                    raise ValueError("Loss-stage baseline fails Stage 3 parity")
                row["stage3_weights_and_policy_exact"] = True
            rows.append(row)
            write(out / "progress.json", rows)
    rank = sorted(
        ARMS,
        key=lambda name: np.mean(
            [row["policy"]["tune_PD"] for row in rows if row["arm"] == name]
        ),
        reverse=True,
    )
    write(
        out / "selection_frozen.json",
        {"ranking": rank, "rows": rows, "HOLD_labels_read": False},
    )
    scoring = read(out / "scoring_source.json")
    if sha(scoring["scoring_path"]) != scoring["scoring_sha256"]:
        raise ValueError("Scoring source changed")
    with np.load(scoring["scoring_path"], allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"], data["ids_hold"])
        truth = z["global_delta_hold"].copy()
    aggregate = []
    for arm in rank:
        group = [row for row in rows if row["arm"] == arm]
        for row in group:
            folder = out / arm / str(row["seed"])
            with np.load(folder / "predictions.npz") as z:
                hold = corr64(z["hold"], truth)
                tune = corr64(z["tune"], data["truth_tune"].cpu().numpy())
            row.update({"hold_PD": float(hold.mean()), "tune_PD": float(tune.mean())})
            np.savez_compressed(folder / "scores.npz", hold=hold, tune=tune)
        aggregate.append(
            {
                "loss_arm": arm,
                "mean_tune_PD": float(np.mean([r["tune_PD"] for r in group])),
                "canonical_hold_PD": next(
                    r["hold_PD"] for r in group if r["seed"] == 123457
                ),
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
            "winner_by_TUNE": rank[0],
        },
    )
    print("PREDICTION_LOSS_SCORED", json.dumps(aggregate), flush=True)


def main() -> None:
    """Dispatch the registered single-term loss study on the original runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original runner required")
    run(args.parent, args.out)


if __name__ == "__main__":
    main()
