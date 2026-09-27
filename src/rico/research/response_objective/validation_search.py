"""Run short, registered three-seed searches on frozen expanded-training inputs.

Configuration and checkpoint selection use validation only. Test arrays are loaded
only after the entire stage has frozen its ranking. Earlier test results remain
research history, not an untouched external benchmark.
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
from pydantic import BaseModel, ConfigDict, Field
from torch.nn import functional as F

from rico.domain.asymmetric_hopfield import REGIMES, TOPKS
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.research.architecture_sweep.io import publish, read, sha, write

from .control_reuse import reuse_control
from .key_geometry import KeyGeometry, build_key_geometry
from .objectives import LossWeights, donor_reference, loss_terms
from .paper_split_losses import (
    EXPANDED_DATA_SHA,
    EXPANDED_PARENT,
    SEEDS,
    require_same_checkpoint,
    validate_axes,
)
from .prediction_loss import KEY_SOURCE
from .ranking_reversal import correlation
from .study import array_sha, forward_trace, load_data, predict, run_one
from .teacher_geometry import entropy, probabilities, teacher
from .training_settings import TrainingSettings


class Candidate(BaseModel):
    """Name and declare every change relative to the expanded KL-only baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    mse_ratio: float = Field(default=0, ge=0, le=10)
    correlation_ratio: float = Field(default=0, ge=0, le=10)
    deployment_ratio: float = Field(default=0, ge=0, le=10)
    key_scale: float = Field(default=1, ge=0, le=10)
    teacher_multiplier: float = Field(default=1, gt=0, le=4)
    key_geometry: KeyGeometry = "coefficient_white"
    donor_family_scale: float = Field(default=1, ge=0, le=4)
    query_weight_power: float = Field(default=0, ge=0, le=2)
    extended_retrieval: bool = False
    settings: TrainingSettings = TrainingSettings()


def bind(data: dict[str, Any], candidate: Candidate) -> dict[str, Any]:
    """Return a shallow copy with explicit transforms; never mutate frozen inputs."""
    local = dict(data)
    local["training_temperature"] = candidate.settings.training_temperature
    key = data["keys"][KEY_SOURCE]
    if candidate.key_geometry != "coefficient_white":
        transformed, transform = build_key_geometry(
            data["coefficient_fit"].cpu().numpy(),
            data["decoder"].cpu().numpy(),
            candidate.key_geometry,
        )
        key = torch.from_numpy(transformed).to(key.device)
        local["key_transform_arrays"] = transform
    if candidate.key_scale != 1:
        key = key * candidate.key_scale
    if candidate.key_scale != 1 or candidate.key_geometry != "coefficient_white":
        local["keys"] = {KEY_SOURCE: key}
    if candidate.donor_family_scale != 1:
        local["donor_family_fit"] = data["family_fit"] * candidate.donor_family_scale
    if candidate.query_weight_power:
        strengths = data["truth_fit"].norm(dim=1)
        median = strengths.median().clamp_min(1e-8)
        weights = (
            (strengths / median).pow(candidate.query_weight_power).clamp(0.25, 4.0)
        )
        local["row_loss_weights_fit"] = (weights / weights.mean()).detach()
    if candidate.extended_retrieval:
        grid = [{"topk": k, "regime": r[0]} for k in TOPKS for r in REGIMES]
        grid += [
            {"topk": k, "temperature": t, "regime": "explicit_fixed"}
            for k in (50, 100, 200, 400, 800, 1703)
            for t in (0.02, 0.03, 0.05, 0.10, 0.15, 0.25)
        ]
        local["retrieval_grid"] = grid
    return local


@torch.no_grad()
def references(
    data: dict[str, Any],
    base: dict[str, torch.Tensor],
    temperature: float,
    multiplier: float,
) -> dict[str, torch.Tensor]:
    """Change teacher sharpness in the same decoded geometry, preserving exact defaults."""
    if multiplier == 1:
        return base
    profiles = {}
    for split in ("fit", "tune"):
        x = data["coefficient_" + split] @ data["decoder"].T
        profiles[split] = F.normalize(x - x.mean(1, keepdim=True), dim=1)
    return {
        s: probabilities(
            profiles[s] @ profiles["fit"].T, temperature * multiplier, s == "fit"
        )
        for s in ("fit", "tune")
    }


def calibrate(
    data: dict[str, Any], refs: dict[str, torch.Tensor], candidate: Candidate
) -> tuple[LossWeights, dict[str, Any]]:
    """Use only initial canonical FIT derivatives to set fixed loss coefficients."""
    configure_reproducible_torch(123457, torch.device("cuda"), fast_cuda=False)
    cfg = candidate.settings
    model = HopfieldEncoder(192, cfg.hidden_dim, cfg.latent_dim).cuda()
    sim, _ = forward_trace(model, data, data["keys"][KEY_SOURCE], "fit")
    terms, _, _ = loss_terms(sim, refs["fit"], data, "fit", data["policies"]["123457"])
    ratios = {
        "donor_kl": 1.0,
        "matched_gene_mse": candidate.mse_ratio,
        "global_correlation": candidate.correlation_ratio,
        "deployment_correlation": candidate.deployment_ratio,
    }
    norms = {}
    for term, ratio in ratios.items():
        if ratio == 0:
            continue
        values = torch.autograd.grad(
            terms[term], tuple(model.parameters()), retain_graph=True
        )
        norm = float(torch.cat([v.flatten() for v in values]).norm())
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Nonpositive or invalid FIT gradient norm: " + term)
        norms[term] = norm
    weights = LossWeights(
        **{
            k: ratio * norms["donor_kl"] / norms[k]
            for k, ratio in ratios.items()
            if ratio
        }
    )
    record = {
        "split": "fit",
        "seed": 123457,
        "epoch": 0,
        "initial_gradient_norms": norms,
        "weights": weights.model_dump(),
        "fixed_across_epochs_and_seeds": cfg.mse_warmup_updates == 0,
        "mse_warmup_updates": cfg.mse_warmup_updates,
        "validation_test_used": False,
    }
    del model, sim, terms
    gc.collect()
    return weights, record


def validate_config(config: dict[str, Any]) -> list[Candidate]:
    """Bound each stage and reject repeated names or missing control."""
    candidates = [Candidate.model_validate(c) for c in config["candidates"]]
    names = [c.name for c in candidates]
    if (
        not candidates
        or len(candidates) > 16
        or len(names) != len(set(names))
        or names[0] != "control"
    ):
        raise ValueError("Need a unique control first and at most sixteen candidates")
    return candidates


def run(out: Path, config_path: Path) -> None:
    """Register then execute a fully paired stage without test-based candidate ranking."""
    config = read(config_path)
    candidates = validate_config(config)
    if sha(EXPANDED_PARENT / "data/data.pt") != EXPANDED_DATA_SHA:
        raise ValueError("Expanded input bytes changed")
    out.mkdir(parents=True, exist_ok=False)
    (out / "data").mkdir()
    for name in ("data.pt", "spec.json", "test_truth.npz", "splits.json"):
        shutil.copy2(EXPANDED_PARENT / "data" / name, out / "data" / name)
    shutil.copy2(
        EXPANDED_PARENT / "cloud_snapshot.ref.json", out / "parent_cloud.ref.json"
    )
    write(
        out / "protocol.json",
        {
            **config,
            "candidates": [c.model_dump() for c in candidates],
            "seeds": list(SEEDS),
            "source_commit": os.environ["GITHUB_SHA"],
            "run_id": os.environ["GITHUB_RUN_ID"],
            "dataset_sha256": EXPANDED_DATA_SHA,
            "counts": [1703, 82, 272],
            "selection": "three-seed mean validation PD only",
            "test_read_after_stage_ranking": True,
            "assay": "canonical RICO CP10K/global-control",
        },
    )
    data = load_data(out / "data")
    validate_axes(data, 1703)
    legacy = donor_reference(data["coefficient_fit"], data["coefficient_fit"], True)
    base_refs, contract = teacher(data, "decoded_effect_pearson", entropy(legacy))
    if contract != read(EXPANDED_PARENT / "teacher_contract.json"):
        raise ValueError("Base teacher differs from original expanded replay")
    write(out / "base_teacher_contract.json", contract)
    ref_run = str(config.get("reference_run", EXPANDED_PARENT.name))
    if not ref_run.isdigit():
        raise ValueError("Reference run ID must be numeric")
    reference = EXPANDED_PARENT.parent / ref_run
    if (
        sha(reference / "summary.json")
        != read(reference / "verified.json")["summary_sha256"]
    ):
        raise ValueError("Control reference has not passed verification")
    rows, calibration = [], {}
    for candidate in candidates:
        local = bind(data, candidate)
        refs = references(
            local, base_refs, contract["temperature"], candidate.teacher_multiplier
        )
        weights, calibration[candidate.name] = calibrate(local, refs, candidate)
        calibration[candidate.name]["key_bank_sha256"] = array_sha(
            local["keys"][KEY_SOURCE].cpu().numpy()
        )
        if "key_transform_arrays" in local:
            folder = out / "key_geometry"
            folder.mkdir(exist_ok=True)
            np.savez_compressed(
                folder / (candidate.name + ".npz"),
                key=local["keys"][KEY_SOURCE].cpu().numpy(),
                **local["key_transform_arrays"],
            )
        write(out / "loss_calibration.json", calibration)
        for seed in SEEDS:
            reused = config.get("reuse_control_run")
            if candidate.name == "control" and reused is not None:
                if not isinstance(reused, str) or not reused.isdigit():
                    raise ValueError("Reused control run must be numeric")
                row = reuse_control(
                    EXPANDED_PARENT.parent / reused,
                    out,
                    seed,
                    candidate.model_dump(),
                    weights.model_dump(),
                    EXPANDED_DATA_SHA,
                )
            else:
                row = run_one(
                    out,
                    local,
                    KEY_SOURCE,
                    seed,
                    references=refs,
                    output_name=candidate.name,
                    weights=weights,
                    settings=candidate.settings,
                    loss_id="expanded-validation-search/" + candidate.name,
                )
            row["candidate"] = candidate.model_dump()
            if candidate.name == "control":
                a = reference / config.get("reference_arm", "kl_only") / str(seed)
                b = out / candidate.name / str(seed)
                require_same_checkpoint(
                    torch.load(
                        a / "checkpoint.pt", map_location="cpu", weights_only=True
                    ),
                    torch.load(
                        b / "checkpoint.pt", map_location="cpu", weights_only=True
                    ),
                )
                with (
                    np.load(a / "predictions.npz", allow_pickle=False) as old,
                    np.load(b / "predictions.npz", allow_pickle=False) as new,
                ):
                    for split in ("tune", "hold"):
                        np.testing.assert_array_equal(old[split], new[split])
                row["control_reproduced_exactly"] = True
            rows.append(row)
            write(out / "progress.json", rows)
        print(
            "CANDIDATE_COMPLETE",
            candidate.name,
            float(
                np.mean(
                    [r["policy"]["tune_PD"] for r in rows if r["arm"] == candidate.name]
                )
            ),
            flush=True,
        )
    means = {
        c.name: float(
            np.mean([r["policy"]["tune_PD"] for r in rows if r["arm"] == c.name])
        )
        for c in candidates
    }
    ranking = sorted(means, key=lambda name: means[name], reverse=True)
    write(
        out / "selections_frozen.json",
        {
            "rows": rows,
            "ranking": ranking,
            "mean_validation_scores": means,
            "test_labels_read": False,
        },
    )
    score(out)


def score(out: Path) -> None:
    """Score all already frozen selections; never promote a model by its test score."""
    frozen = read(out / "selections_frozen.json")
    data = load_data(out / "data")
    with np.load(out / "data/test_truth.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], data["ids_hold"])
        truth = z["truth"].copy()
    rows = frozen["rows"]
    for row in rows:
        with np.load(
            out / row["arm"] / str(row["seed"]) / "predictions.npz", allow_pickle=False
        ) as z:
            row["test_PD"] = float(correlation(z["hold"], truth).mean())
            row["validation_PD"] = float(
                correlation(z["tune"], data["truth_tune"].cpu().numpy()).mean()
            )
    aggregate = []
    for name in frozen["ranking"]:
        group = [r for r in rows if r["arm"] == name]
        aggregate.append(
            {
                "name": name,
                "mean_validation_PD": float(
                    np.mean([r["validation_PD"] for r in group])
                ),
                "canonical_test_PD": group[0]["test_PD"],
                "mean_test_PD": float(np.mean([r["test_PD"] for r in group])),
                "validation_by_seed": [r["validation_PD"] for r in group],
                "test_by_seed": [r["test_PD"] for r in group],
                "selected_epochs": [r["policy"]["epoch"] for r in group],
                "candidate": group[0]["candidate"],
            }
        )
    write(
        out / "summary.json",
        {
            "aggregate": aggregate,
            "rows": rows,
            "winner_by_validation": frozen["ranking"][0],
            "fits": len(rows),
            "model_selection_test_access": False,
        },
    )
    print("VALIDATION_SEARCH_SCORED", json.dumps(aggregate), flush=True)


def verify(out: Path) -> None:
    """Replay every selected prediction and publish exact inference settings and traces."""
    data = load_data(out / "data")
    if (
        sha(out / "data/test_truth.npz")
        != read(out / "data/spec.json")["test_truth_sha256"]
    ):
        raise ValueError("Isolated test truth changed")
    rows = read(out / "selections_frozen.json")["rows"]
    records = []
    for row in rows:
        candidate = Candidate.model_validate(row["candidate"])
        local = bind(data, candidate)
        folder = out / row["arm"] / str(row["seed"])
        for f, field in (
            ("checkpoint.pt", "checkpoint_sha256"),
            ("predictions.npz", "predictions_sha256"),
            ("epochs.jsonl", "epochs_sha256"),
        ):
            if sha(folder / f) != row[field]:
                raise ValueError("Fit artifact changed: " + str(folder / f))
        with (folder / "epochs.jsonl").open() as stream:
            if [json.loads(line)["epoch"] for line in stream] != list(
                range(candidate.settings.epochs + 1)
            ):
                raise ValueError("Incomplete learning history")
        configure_reproducible_torch(row["seed"], torch.device("cuda"), fast_cuda=False)
        model = HopfieldEncoder(
            192, candidate.settings.hidden_dim, candidate.settings.latent_dim
        ).cuda()
        cp = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(cp["state_dict"])
        with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
            for split in ("tune", "hold"):
                np.testing.assert_array_equal(
                    predict(
                        model, local, local["keys"][KEY_SOURCE], split, cp["policy"]
                    )
                    .cpu()
                    .numpy(),
                    saved[split],
                )
        records.append({"arm": row["arm"], "seed": row["seed"], "max_abs": 0.0})
    write(
        out / "verified.json",
        {
            "records": records,
            "prediction_matrices": len(records) * 2,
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
        "experiments/response_objective/expanded_validation_search/"
        + os.environ["GITHUB_RUN_ID"],
    )
    print("VALIDATION_SEARCH_PINNED", json.dumps(ref["snapshot"]), flush=True)


def main() -> None:
    """Execute or verify a registered search on the original L4 only."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify", "complete"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "mantra-rico-l4":
        raise RuntimeError("Original L4 required")
    if args.phase == "run":
        if args.config is None:
            raise ValueError("A predeclared configuration is required")
        run(args.out, args.config)
    else:
        if args.phase == "complete":
            score(args.out)
        verify(args.out)


if __name__ == "__main__":
    main()
