"""Replay the lower-MSE recipe and donor-identity removal on the original split.

All six arms use authenticated original 1427/357/273 inputs. Two historical
controls anchor parity; the remaining four isolate removal and cross-split design
transfer. No expanded-split checkpoint or response-trained input is imported.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.research.architecture_sweep.io import publish, read, sha, write

from .objectives import donor_reference
from .paper_split_losses import SEEDS, paired_summary, require_same_checkpoint
from .prediction_loss import KEY_SOURCE, initial_weights
from .ranking_reversal import correlation
from .study import array_sha, load_data, predict, run_one
from .teacher_geometry import entropy, teacher
from .validation_search import Candidate, bind, calibrate, references, score

PARENT = Path(
    "/home/machina/rico-controlstate-stopping-experiment/response_objective/36203989308"
)
DATA_SHA = "dbbf82a696dff49c406840edcee90d6ffb12670addcac63450cba0855e9f4378"
CANDIDATES = (
    Candidate(name="kl_only"),
    Candidate(name="kl_plus_mse_0p1", mse_ratio=0.1),
    Candidate(name="response_only_kl", donor_family_scale=0),
    Candidate(name="response_only_mse", donor_family_scale=0, mse_ratio=0.1),
    Candidate(
        name="aligned_kl",
        donor_family_scale=0,
        key_geometry="decoded_white",
        teacher_multiplier=1.4,
    ),
    Candidate(
        name="aligned_mse",
        donor_family_scale=0,
        key_geometry="decoded_white",
        teacher_multiplier=1.4,
        mse_ratio=0.1,
    ),
)


def original_inputs(data: dict[str, Any]) -> dict[str, Any]:
    """Enforce original axes and erase only redundant named query aliases."""
    axes = [data["ids_" + s] for s in ("fit", "tune", "hold")]
    if [len(a) for a in axes] != [1427, 357, 273]:
        raise ValueError("Wrong split: original 1427/357/273 required")
    flat = sum(axes, [])
    if len(set(flat)) != 2057 or "ctrl" in flat:
        raise ValueError("Duplicate, intersecting or control perturbation axes")
    if data["values"].shape != (1427, 5000):
        raise ValueError("Donor values do not align with original FIT")
    if any(k in data for k in ("truth_hold", "matched_hold", "coefficient_hold")):
        raise ValueError("Original HOLD truth must be outside training inputs")
    for value in data.get("query_family_by_arm", {}).values():
        if not torch.equal(value, data["family_fit"]):
            raise ValueError("Cannot erase nontrivial query override")
    local = dict(data)
    local.pop("query_family_by_arm", None)
    local["keys"] = {KEY_SOURCE: data["keys"][KEY_SOURCE]}
    return local


def run(out: Path) -> None:
    """Train six declared configurations, freezing validation choices before HOLD."""
    if sha(PARENT / "data.pt") != DATA_SHA:
        raise ValueError("Original dataset bytes changed")
    if sha(PARENT / "summary.json") != read(PARENT / "verified.json")["summary_sha256"]:
        raise ValueError("Parent reference unverified")
    cpu = original_inputs(
        torch.load(PARENT / "data.pt", map_location="cpu", weights_only=True)
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "data").mkdir()
    torch.save(cpu, out / "data/data.pt")
    write(
        out / "data/spec.json",
        {
            "dataset_sha256": sha(out / "data/data.pt"),
            "parent_dataset_sha256": DATA_SHA,
        },
    )
    for name in ("cloud_snapshot.ref.json", "scoring_source.json"):
        shutil.copy2(PARENT / name, out / ("parent_" + name))
    write(
        out / "protocol.json",
        {
            "run_id": os.environ["GITHUB_RUN_ID"],
            "source_commit": os.environ["GITHUB_SHA"],
            "parent_run": PARENT.name,
            "parent_dataset_sha256": DATA_SHA,
            "counts": [1427, 357, 273],
            "candidates": [c.model_dump() for c in CANDIDATES],
            "seeds": list(SEEDS),
            "updates": 180,
            "selection": "per-seed original TUNE policies then mean TUNE rank",
            "calibration": "initial canonical FIT-only parameter-gradient ratio; fixed thereafter",
            "fixed_transfer_readout": 0.75,
            "readout_scale_selected_on_original_TUNE": False,
            "assay": "RICO CP10K log1p global-control PD",
            "same_original_upstream_data_all_arms": True,
            "expanded_supervised_inputs_imported": False,
        },
    )
    configure_reproducible_torch(123457, torch.device("cuda"), fast_cuda=False)
    data = load_data(out / "data")
    legacy = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    base_refs, contract = teacher(data, "decoded_effect_pearson", entropy(legacy))
    if contract != read(PARENT / "teacher_contract.json"):
        raise ValueError("Original teacher parity failed")
    write(out / "base_teacher_contract.json", contract)
    historical = read(PARENT / "spec.json")["weights_by_arm"]
    control_weights, control_calibration = initial_weights(data, base_refs)
    write(out / "historical_loss_calibration.json", control_calibration)
    rows, calibrations = [], {}
    for candidate in CANDIDATES:
        local = bind(data, candidate)
        refs = references(
            local, base_refs, contract["temperature"], candidate.teacher_multiplier
        )
        weights, record = calibrate(local, refs, candidate)
        if candidate.name in historical:
            if not np.isclose(
                weights.matched_gene_mse,
                historical[candidate.name]["matched_gene_mse"],
                rtol=1e-12,
                atol=0,
            ):
                raise ValueError("Historical gradient-ratio calibration differs")
            weights = control_weights[candidate.name]
            record["weights"] = weights.model_dump()
            record["historical_weight_arithmetic_preserved"] = True
        if (
            candidate.name in historical
            and weights.model_dump() != historical[candidate.name]
        ):
            raise ValueError("Historical FIT loss calibration changed")
        record["key_sha256"] = array_sha(local["keys"][KEY_SOURCE].cpu().numpy())
        record["teacher_temperature"] = (
            contract["temperature"] * candidate.teacher_multiplier
        )
        calibrations[candidate.name] = record
        write(out / "loss_calibration.json", calibrations)
        if "key_transform_arrays" in local:
            (out / "key_geometry").mkdir(exist_ok=True)
            np.savez_compressed(
                out / "key_geometry" / (candidate.name + ".npz"),
                **local["key_transform_arrays"],
            )
        for seed in SEEDS:
            row = run_one(
                out,
                local,
                KEY_SOURCE,
                seed,
                references=refs,
                output_name=candidate.name,
                weights=weights,
                settings=candidate.settings,
                loss_id="original-split-final/" + candidate.name,
            )
            row["candidate"] = candidate.model_dump()
            if candidate.name in ("kl_only", "kl_plus_mse_0p1"):
                old = PARENT / candidate.name / str(seed)
                new = out / candidate.name / str(seed)
                require_same_checkpoint(
                    torch.load(
                        old / "checkpoint.pt", weights_only=True, map_location="cpu"
                    ),
                    torch.load(
                        new / "checkpoint.pt", weights_only=True, map_location="cpu"
                    ),
                )
                with (
                    np.load(old / "predictions.npz") as a,
                    np.load(new / "predictions.npz") as b,
                ):
                    for split in ("tune", "hold"):
                        np.testing.assert_array_equal(a[split], b[split])
                row["historical_checkpoint_policy_predictions_exact"] = True
            rows.append(row)
            write(out / "progress.json", rows)
        print("ORIGINAL_ARM_COMPLETE", candidate.name, flush=True)
    means = {
        c.name: float(
            np.mean([r["policy"]["tune_PD"] for r in rows if r["arm"] == c.name])
        )
        for c in CANDIDATES
    }
    write(
        out / "selections_frozen.json",
        {
            "rows": rows,
            "ranking": sorted(means, key=lambda k: means[k], reverse=True),
            "mean_validation_scores": means,
            "test_labels_read": False,
        },
    )
    scoring = read(out / "parent_scoring_source.json")
    if sha(scoring["scoring_path"]) != scoring["scoring_sha256"]:
        raise ValueError("Scoring archive changed")
    with np.load(scoring["scoring_path"], allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"], data["ids_hold"])
        if "response_gene_ids" in z:
            np.testing.assert_array_equal(z["response_gene_ids"], data["gene_ids"])
        np.savez_compressed(
            out / "data/test_truth.npz",
            ids=z["perts_hold"],
            truth=z["global_delta_hold"],
        )
    spec = read(out / "data/spec.json")
    spec["test_truth_sha256"] = sha(out / "data/test_truth.npz")
    write(out / "data/spec.json", spec)
    score(out)
    supplemental(out)


def supplemental(out: Path) -> None:
    """Measure predeclared contrasts and fixed .75 readout transfer, never select by HOLD."""
    data = load_data(out / "data")
    with np.load(out / "data/test_truth.npz") as z:
        truths = {"tune": data["truth_tune"].cpu().numpy(), "hold": z["truth"].copy()}
    scores: dict[str, dict[str, np.ndarray]] = {}
    transferred = []
    for c in CANDIDATES:
        scores[c.name] = {
            s: np.stack(
                [
                    correlation(
                        np.load(out / c.name / str(seed) / "predictions.npz")[s],
                        truths[s],
                    )
                    for seed in SEEDS
                ]
            )
            for s in truths
        }
        if c.name.startswith("aligned_"):
            record: dict[str, Any] = {
                "arm": c.name,
                "shift_scale": 0.75,
                "fixed_before_replay": True,
            }
            for s, truth in truths.items():
                vals = []
                for seed in SEEDS:
                    with np.load(out / c.name / str(seed) / "predictions.npz") as z:
                        vals.append(
                            float(
                                correlation(
                                    z[s] - 0.25 * data["shift_" + s].cpu().numpy(),
                                    truth,
                                ).mean()
                            )
                        )
                record[s + "_by_seed"] = vals
                record["mean_" + s + "_PD"] = float(np.mean(vals))
            transferred.append(record)
    contrasts = [
        ("kl_plus_mse_0p1", "kl_only"),
        ("response_only_kl", "kl_only"),
        ("response_only_mse", "kl_plus_mse_0p1"),
        ("response_only_mse", "response_only_kl"),
        ("aligned_kl", "response_only_kl"),
        ("aligned_mse", "aligned_kl"),
    ]
    paired = {
        a + "_minus_" + b: {
            s: paired_summary((scores[a][s] - scores[b][s]).mean(0)) for s in truths
        }
        for a, b in contrasts
    }
    cast(Any, np.savez_compressed)(
        out / "per_perturbation_scores.npz",
        **{a + "__" + s: v for a, sv in scores.items() for s, v in sv.items()},
    )
    write(
        out / "paired_and_transfer.json",
        {"paired": paired, "fixed_shift_transfer": transferred},
    )


def verify(out: Path) -> None:
    """Replay every original-split checkpoint with its exact donor representation."""
    data = load_data(out / "data")
    original_inputs(data)
    if (
        sha(out / "data/test_truth.npz")
        != read(out / "data/spec.json")["test_truth_sha256"]
    ):
        raise ValueError("Test targets changed")
    rows = read(out / "selections_frozen.json")["rows"]
    records = []
    for row in rows:
        c = Candidate.model_validate(row["candidate"])
        local = bind(data, c)
        folder = out / c.name / str(row["seed"])
        for filename, field in [
            ("checkpoint.pt", "checkpoint_sha256"),
            ("predictions.npz", "predictions_sha256"),
            ("epochs.jsonl", "epochs_sha256"),
        ]:
            if sha(folder / filename) != row[field]:
                raise ValueError("Artifact changed: " + str(folder / filename))
        with (folder / "epochs.jsonl").open() as stream:
            if [json.loads(x)["epoch"] for x in stream] != list(range(181)):
                raise ValueError("Missing epoch measurements")
        configure_reproducible_torch(row["seed"], torch.device("cuda"), fast_cuda=False)
        model = HopfieldEncoder(192, 384, 128).cuda()
        cp = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(cp["state_dict"])
        with np.load(folder / "predictions.npz") as z:
            for s in ("tune", "hold"):
                actual = (
                    predict(model, local, local["keys"][KEY_SOURCE], s, cp["policy"])
                    .cpu()
                    .numpy()
                )
                np.testing.assert_array_equal(actual, z[s])
        records.append({"arm": c.name, "seed": row["seed"], "replay_max_abs": 0.0})
    write(
        out / "verified.json",
        {
            "fresh_process": True,
            "records": records,
            "prediction_matrices": len(records) * 2,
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
        "experiments/response_objective/original_split_final/"
        + os.environ["GITHUB_RUN_ID"],
    )
    print("ORIGINAL_FINAL_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main() -> None:
    """Execute the final original-split comparison on the authorized original L4."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original L4 required")
    (run if args.phase == "run" else verify)(args.out)


if __name__ == "__main__":
    main()
