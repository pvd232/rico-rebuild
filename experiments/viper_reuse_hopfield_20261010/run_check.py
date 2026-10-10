"""Measure Viper execution/reuse against the three certified Hopfield checkpoints.

`certified_inputs` verifies model/input identities and declares prediction inputs.
`prediction_comparison` compares axes, array bits and scores on the named device.
`run_check` executes the stage, saves timings before reporting, and checks outputs.
`main` provides the reproducible command-line entry point.

Example: PYTHONPATH=/path/to/viper/src python -m
experiments.viper_reuse_hopfield_20261010.run_check --label candidate --device mps
"""

from __future__ import annotations

import argparse
import json
import statistics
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
from viper.references import GitFileRef
from viper.restoration import ArtifactRestoreSelector
from viper.runtime import (
    CPUComputeSpec,
    CUDAComputeSpec,
    LocalEnvSpec,
    observe_python_env,
)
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
from rico.repository import git_source_environment, read_git_source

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
        for split in SPLITS:
            reference = model[split + "_predictions"]
            path = root / reference["path"]
            if (
                path.stat().st_size != reference["bytes"]
                or file_sha256(path) != reference["sha256"]
            ):
                raise ValueError(f"Certified reference bytes changed: {seed}_{split}")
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


def prediction_comparison(
    candidate: Path,
    reference: Path,
    *,
    score_device: Literal["cpu", "cuda"] = "cpu",
) -> dict[str, Any]:
    """Require identical dtype and prediction bits, ordered axes and exact scores."""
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
        if (
            not np.isfinite(prediction).all()
            or not np.isfinite(baseline).all()
            or prediction.shape != baseline.shape
        ):
            raise ValueError("Prediction shape or finiteness differs")
        score = pearson_delta_torch(prediction, expected["target"], device=score_device)
        reference_score = pearson_delta_torch(
            baseline, expected["target"], device=score_device
        )
        return {
            "prediction_shape": list(prediction.shape),
            "prediction_arrays_exact": (
                prediction.dtype == baseline.dtype
                and prediction.tobytes(order="C") == baseline.tobytes(order="C")
            ),
            "prediction_dtype": str(prediction.dtype),
            "reference_prediction_dtype": str(baseline.dtype),
            "prediction_max_abs_difference": float(
                np.max(np.abs(prediction - baseline))
            ),
            "pearson_delta": score,
            "reference_pearson_delta": reference_score,
            "score_difference": score - reference_score,
            "score_exact": score == reference_score,
            "score_device": score_device,
        }


def compare_saved_predictions(
    run_report: dict[str, Any],
    models: dict[str, Any],
    original: Path | None,
    *,
    score_device: Literal["cpu", "cuda"] = "cpu",
) -> Path:
    """Score an existing immutable bundle without executing another model forward."""
    predictions = (
        ROOT / run_report["run"]
    ).parent / "artifacts/predict_certified_hopfield/predictions/predictions"
    comparisons = {}
    for seed, model in zip(SEEDS, models["seeds"], strict=True):
        for split in SPLITS:
            candidate = predictions / f"seed_{seed}_{split}.npz"
            expected = ROOT / model[split + "_predictions"]["path"]
            comparison = prediction_comparison(
                candidate, expected, score_device=score_device
            )
            if score_device == "cuda":
                certified_score = model[f"canonical_{split.upper()}_PD"]
                comparison["certified_pearson_delta"] = certified_score
                comparison["score_matches_certificate_exactly"] = (
                    comparison["pearson_delta"] == certified_score
                )
            if original is not None:
                comparison["reuse_file_bytes_exact"] = file_sha256(
                    candidate
                ) == file_sha256(original / candidate.name)
            comparisons[f"{seed}_{split}"] = comparison
    run_report["comparison"] = comparisons
    run_report["mean_hold_pearson_delta"] = statistics.mean(
        comparisons[f"{seed}_hold"]["pearson_delta"] for seed in SEEDS
    )
    run_report.pop("certification_within_tolerance", None)
    run_report["certification_parity"] = all(
        value["prediction_arrays_exact"]
        and value["score_exact"]
        and value.get("score_matches_certificate_exactly", True)
        for value in comparisons.values()
    )
    run_report["reuse_bytes_exact"] = all(
        value.get("reuse_file_bytes_exact", True) for value in comparisons.values()
    )
    return predictions


def require_exact_parity(run_report: dict[str, Any]) -> None:
    """Fail closed unless both certified predictions and repeat files match exactly."""
    if not run_report.get("certification_parity") or not run_report.get(
        "reuse_bytes_exact"
    ):
        raise ValueError(
            "Exact certification or repeat-file parity failed; saved outputs retained"
        )


def recheck_saved(
    label: str, device: str, *, score_device: Literal["cpu", "cuda"] = "cpu"
) -> Path:
    """Write a new strict report from retained measurements; preserve the old report."""
    original = DIRECTORY / "diagnostics" / f"{label}_{device}.json"
    suffix = "parity" if score_device == "cpu" else "cuda_scores_parity"
    diagnostic = original.with_name(f"{label}_{device}_{suffix}.json")
    if diagnostic.exists():
        raise FileExistsError(diagnostic)
    _, models = certified_inputs(ROOT)
    report = json.loads(original.read_bytes())
    if not report["runs"]:
        raise ValueError("No saved measurement to check")
    report["original_report_sha256"] = file_sha256(original)
    report["checker_source_commit"] = read_git_source(ROOT).commit
    report["checker_file_sha256"] = file_sha256(Path(__file__))
    report["comparison_standard"] = (
        f"exact dtype, prediction bits, axes and {score_device} score; zero tolerance"
    )
    for name in ("prediction_rtol", "prediction_atol", "pearson_delta_tolerance"):
        report.pop(name, None)
    first: Path | None = None
    for run_report in report["runs"]:
        predictions = compare_saved_predictions(
            run_report, models, first, score_device=score_device
        )
        first = first or predictions
    diagnostic.write_text(json.dumps(report, indent=2) + "\n")
    for run_report in report["runs"]:
        require_exact_parity(run_report)
    return diagnostic


def run_check(label: str, device: Literal["cpu", "mps", "cuda"], repeats: int) -> Path:
    """Retain every terminal run before comparing same-device reuse and certification."""
    if label not in {"baseline", "candidate"} or device not in {"cpu", "mps", "cuda"}:
        raise ValueError("Unsupported execution label or device")
    if not 1 <= repeats <= 5:
        raise ValueError("Repeat count must be between one and five")
    diagnostic = DIRECTORY / "diagnostics" / f"{label}_{device}.json"
    if diagnostic.exists():
        raise FileExistsError(diagnostic)
    diagnostic.parent.mkdir(parents=True, exist_ok=True)
    inputs, models = certified_inputs(ROOT)
    source = read_git_source(ROOT)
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
        compute=(
            CUDAComputeSpec(model="NVIDIA L4", count=1)
            if device == "cuda"
            else CPUComputeSpec()
        ),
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
        "comparison_standard": f"exact dtype, prediction bits, axes and {'cuda' if device == 'cuda' else 'cpu'} score; zero tolerance",
        "scope": "checkpoint inference, input capture and complete run verification; no training",
        "runs": [],
    }
    original_predictions: Path | None = None
    for index in range(repeats):
        started = time.perf_counter()
        with git_source_environment(source):
            completed = execution.run(
                plan(experiment=study, source=source, env=environment),
                repository_root=ROOT,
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
        compare_saved_predictions(
            run_report,
            models,
            original_predictions,
            score_device="cuda" if device == "cuda" else "cpu",
        )
        diagnostic.write_text(json.dumps(report, indent=2) + "\n")
        require_exact_parity(run_report)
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
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--compare-saved", action="store_true")
    parser.add_argument(
        "--score-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Scoring backend for --compare-saved; CUDA also requires exact certified scores",
    )
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1 or args.repeats > 5:
        parser.error("--repeats must be between one and five")
    print(
        recheck_saved(args.label, args.device, score_device=args.score_device)
        if args.compare_saved
        else run_check(args.label, args.device, args.repeats)
    )


if __name__ == "__main__":
    main()
