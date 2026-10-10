"""Measure Viper execution/reuse against the three certified Hopfield checkpoints.

`certified_inputs` verifies model/input identities and declares prediction inputs.
`prediction_comparison` compares axes, arrays and CPU-scored Pearson delta.
`run_check` executes the stage, saves timings before reporting, and checks outputs.
`main` provides the reproducible command-line entry point.

Example: PYTHONPATH=/path/to/viper/src python -m
experiments.viper_reuse_hopfield_20261010.run_check --label candidate --device mps
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from viper import execution
from viper._source import RunFetcher
from viper.authoring import (
    StageInputDraft,
    experiment,
    input,
    plan,
    replicate,
    stage,
    variant,
)
from viper.evidence import VerificationPolicy
from viper.outputs import StageOutputs, output
from viper.references import GitFileRef, GitSource
from viper.restoration import ArtifactRestoreSelector
from viper.runtime import LocalEnvSpec, observe_python_env
from viper.stages import ResolvedInternalSpec
from viper.storage import LocalArtifactStore
from viper.verification import verify_run_result

from experiments.viper_reuse_hopfield_20261010.prediction_stage import (
    SEEDS,
    SPLITS,
    LocalPredictionConfig,
    load_predictions,
    predict_certified,
)
from rico.domain.mil.serialization import file_sha256
from rico.metrics.pearson import pearson_delta_torch

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]


def certified_inputs(root: Path) -> tuple[dict[str, StageInputDraft], dict[str, Any]]:
    """Require the exact retained model and prepared-input hashes before execution."""
    models = json.loads((root / "models/asymmetric_hopfield.json").read_bytes())
    if models["model_id"] != "asymmetric_hopfield_all_treated_ot_20261007":
        raise ValueError("The certified Hopfield model pointer changed")
    references = json.loads((root / models["model_inputs"]).read_bytes())["files"]
    files = {name: references[name] for name in ("fit_data", "queries", "keys")}
    for seed, model in zip(SEEDS, models["seeds"], strict=True):
        if model["canonical_seed"] != seed:
            raise ValueError("Certified seed membership changed")
        files[f"checkpoint_{seed}"] = model["selected_checkpoint"]
    inputs: dict[str, StageInputDraft] = {}
    for name, reference in files.items():
        path = root / reference["path"]
        if (
            path.stat().st_size != reference["bytes"]
            or file_sha256(path) != reference["sha256"]
        ):
            raise ValueError(f"Certified input bytes changed: {name}")
        inputs[name] = input(name, path=reference["path"], data_role="validation")
    return inputs, models


def prediction_comparison(candidate: Path, reference: Path) -> dict[str, Any]:
    """Compare named biological axes, finite predictions and the retained score."""
    with (
        np.load(candidate, allow_pickle=False) as actual,
        np.load(reference, allow_pickle=False) as expected,
    ):
        for axis in ("perts", "genes"):
            np.testing.assert_array_equal(
                actual[axis].astype(str), expected[axis].astype(str)
            )
        prediction = actual["prediction"]
        baseline = expected["prediction"]
        if not np.isfinite(prediction).all() or prediction.shape != baseline.shape:
            raise ValueError("Prediction shape or finiteness differs")
        score = pearson_delta_torch(prediction, expected["target"], device="cpu")
        reference_score = pearson_delta_torch(
            baseline, expected["target"], device="cpu"
        )
        return {
            "prediction_shape": list(prediction.shape),
            "prediction_arrays_exact": bool(np.array_equal(prediction, baseline)),
            "prediction_max_abs_difference": float(
                np.max(np.abs(prediction - baseline))
            ),
            "prediction_allclose": bool(
                np.allclose(prediction, baseline, rtol=1e-4, atol=1e-4)
            ),
            "pearson_delta": score,
            "reference_pearson_delta": reference_score,
            "score_difference": score - reference_score,
            "score_within_tolerance": abs(score - reference_score) <= 1e-6,
        }


def run_check(label: str, device: Literal["cpu", "mps"], repeats: int) -> Path:
    """Retain every terminal run before comparing same-device reuse and certification."""
    if label not in {"baseline", "candidate"} or device not in {"cpu", "mps"}:
        raise ValueError("Unsupported execution label or device")
    diagnostic = DIRECTORY / "diagnostics" / f"{label}_{device}.json"
    if diagnostic.exists():
        raise FileExistsError(diagnostic)
    diagnostic.parent.mkdir(parents=True, exist_ok=True)
    inputs, models = certified_inputs(ROOT)
    source = GitSource.model_validate(
        {
            "repository": "https://github.com/pvd232/rico-rebuild.git",
            "commit": subprocess.run(
                ("git", "-C", str(ROOT), "rev-parse", "HEAD"),
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
        }
    )
    prediction = stage(
        predict_certified,
        stage_id="predict_certified_hopfield",
        config=LocalPredictionConfig(device=device),
        inputs=inputs,
        outputs=StageOutputs(
            predictions=output(
                path="predictions",
                kind="bundle",
                loader=load_predictions,
                data_role="validation",
            )
        ),
        reuse="verified",
        file_access="declared",
    )
    study = experiment(
        experiment_id=f"hopfield_reuse_{label}_{device}_20261010",
        variants=(
            variant(
                "certified",
                stages=(prediction,),
                estimator=prediction.outputs["predictions"],
            ),
        ),
        replicates=(replicate(seed=123457),),
    )
    environment = LocalEnvSpec(
        lockfile=GitFileRef(
            repository=source.repository, commit=source.commit, path="pyproject.toml"
        ),
        python_env=observe_python_env(),
    )
    report: dict[str, Any] = {
        "model_id": models["model_id"],
        "seeds": SEEDS,
        "device": device,
        "source_commit": source.commit,
        "prediction_rtol": 1e-4,
        "prediction_atol": 1e-4,
        "pearson_delta_tolerance": 1e-6,
        "scope": "checkpoint inference, input capture and complete run verification; no training",
        "runs": [],
    }
    original_predictions: Path | None = None
    for index in range(repeats):
        started = time.perf_counter()
        completed = execution.run(
            plan(experiment=study, source=source, env=environment), repository_root=ROOT
        )
        wall_seconds = time.perf_counter() - started
        run_directory = completed.path.parent
        stage_ref = completed.latest_attempt.resolved_stages[0]
        # Store the run and timing before a downstream comparison can fail.
        run_report: dict[str, Any] = {
            "run": str(completed.path.relative_to(ROOT)),
            "reference": completed.reference.model_dump(mode="json"),
            "wall_seconds": wall_seconds,
        }
        report["runs"].append(run_report)
        diagnostic.write_text(json.dumps(report, indent=2) + "\n")
        run_report["stage_reference"] = stage_ref.model_dump(mode="json")
        verified = verify_run_result(
            completed.record,
            policy=VerificationPolicy(
                trusted_source_repositories=frozenset({str(source.repository)})
            ),
            fetcher=RunFetcher(ROOT, LocalArtifactStore(ROOT), str(source.repository)),
        )
        run_report["verified"] = True
        resolved_stage = verified.resolved_stages["predict_certified_hopfield"]
        if not isinstance(resolved_stage, ResolvedInternalSpec):
            raise TypeError("Expected checkpoint inference stage")
        run_report["completion"] = resolved_stage.completion.model_dump(mode="json")
        run_report["reuse_receipt"] = (
            verified.reuse["predict_certified_hopfield"].model_dump(mode="json")
            if "predict_certified_hopfield" in verified.reuse
            else None
        )
        execution.restore(
            ROOT,
            completed.reference,
            artifacts=(
                ArtifactRestoreSelector(
                    stage_id="predict_certified_hopfield", artifact_name="predictions"
                ),
            ),
        )
        predictions = (
            run_directory
            / "artifacts/predict_certified_hopfield/predictions/predictions"
        )
        run_report["compute"] = json.loads((predictions / "compute.json").read_bytes())
        comparisons = {}
        for seed, model in zip(SEEDS, models["seeds"], strict=True):
            for split in SPLITS:
                candidate = predictions / f"seed_{seed}_{split}.npz"
                expected = ROOT / model[split + "_predictions"]["path"]
                comparison = prediction_comparison(candidate, expected)
                if original_predictions is not None:
                    comparison["reuse_file_bytes_exact"] = file_sha256(
                        candidate
                    ) == file_sha256(original_predictions / candidate.name)
                comparisons[f"{seed}_{split}"] = comparison
        run_report["comparison"] = comparisons
        run_report["mean_hold_pearson_delta"] = statistics.mean(
            comparisons[f"{seed}_hold"]["pearson_delta"] for seed in SEEDS
        )
        run_report["certification_within_tolerance"] = all(
            value["prediction_allclose"] and value["score_within_tolerance"]
            for value in comparisons.values()
        )
        run_report["reuse_bytes_exact"] = all(
            value.get("reuse_file_bytes_exact", True) for value in comparisons.values()
        )
        diagnostic.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "repeat": index,
                    "wall_seconds": wall_seconds,
                    "completion": run_report["completion"]["kind"],
                    "mean_hold": run_report["mean_hold_pearson_delta"],
                }
            ),
            flush=True,
        )
        original_predictions = original_predictions or predictions
    return diagnostic


def main() -> None:
    """Select the candidate/baseline label, accelerator and bounded repeat count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1 or args.repeats > 5:
        parser.error("--repeats must be between one and five")
    print(run_check(args.label, args.device, args.repeats))


if __name__ == "__main__":
    main()
