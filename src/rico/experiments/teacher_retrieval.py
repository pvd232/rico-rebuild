"""One VIPER experiment isolating the teacher and explicit donor retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import api, execution
from viper.artifact_values import Artifact
from viper.artifacts import artifact, artifact_reference
from viper.authoring import ExperimentDraft, RunPlanDraft, expand, experiment, replicate
from viper.benchmark import BenchmarkDraft
from viper.roles import DataRole
from viper.storage import workflow

from rico.commands.compute import GPU, execute_plan
from rico.domain.mil.fit_folds import SEEDS
from rico.domain.mil.settings import PredictorLoss, TeacherUpdates
from rico.experiments.p7_process_ablation import arm_config, preflight
from rico.experiments.score_p7_control import TRUTH_SHA
from rico.plans.mil import declare_mil_variant
from rico.plans.model_inputs import read_references
from rico.stages.mil.config import MILTrainConfig

STUDY = "teacher_retrieval"
BANK_INTENT = Path("experiments/p7_process_ablation/intent/grouped.json")


def variants() -> dict[str, MILTrainConfig]:
    """Hold the native learned-G, six-field sigmoid architecture fixed."""
    common = {
        **arm_config("grouped").model_dump(),
        "program_routing": "historical_sigmoid",
        "replicate_seeds": SEEDS,
    }
    return {
        name: MILTrainConfig.model_validate({**common, **changes})
        for name, changes in {
            "reference": {"key_source": "alternating"},
            "no_direct": {"teacher": TeacherUpdates(objective="no_direct")},
            "no_retrieval": {"teacher": TeacherUpdates(objective="no_retrieval")},
            "frozen": {"key_source": "frozen"},
            "anchors": {"key_source": "anchors"},
            "direct_student": {
                "key_source": "direct",
                "loss": PredictorLoss(alignment=0, metric_regularization=0),
            },
        }.items()
    }


def declare(
    inputs: dict[str, Artifact], split: Artifact, truth: Artifact
) -> tuple[ExperimentDraft, BenchmarkDraft]:
    """Bind HOLD only to the evaluation stage after the selected estimator."""
    if split.data_role != DataRole.BENCHMARK or truth.data_role != DataRole.BENCHMARK:
        raise ValueError("HOLD requires benchmark artifacts")
    if any(x.data_role not in (DataRole.TRAIN, DataRole.TUNE) for x in inputs.values()):
        raise ValueError("Unexpected training input role")
    arms, benchmarks = zip(
        *(
            declare_mil_variant(name, STUDY, inputs, split, truth, config)
            for name, config in variants().items()
        ),
        strict=True,
    )
    if any(b != benchmarks[0] for b in benchmarks):
        raise ValueError("Every variant must use the identical HOLD benchmark")
    return experiment(
        experiment_id=STUDY,
        variants=arms,
        replicates=tuple(replicate(seed=seed) for seed in SEEDS),
    ), benchmarks[0]


def prepare(
    root: Path, model_inputs: Path, benchmark_inputs: Path
) -> tuple[ExperimentDraft, BenchmarkDraft]:
    """Authenticate the common bank and ensure the scorer refers to the same axes."""
    inputs, _ = preflight(root, "grouped", model_inputs, BANK_INTENT)
    scoring = read_references(root / benchmark_inputs)
    # The process graph changes the response-data artifact. Pin the benchmark
    # bytes themselves so the original scorer and graph-extended bank can pair.
    for name, filename in (
        ("benchmark_split", "split.npz"),
        ("benchmark_truth", "hold.npz"),
    ):
        pointer = scoring[name]
        reference = artifact_reference(
            pointer.run,
            pointer.artifact,
            root=root,
            benchmark_result=pointer.benchmark_result,
        )
        if reference.sha256 != TRUTH_SHA[filename]:
            raise ValueError(f"Unexpected HOLD benchmark identity for {name}")
    return declare(
        inputs,
        artifact(scoring["benchmark_split"], root=root),
        artifact(scoring["benchmark_truth"], root=root),
    )


def confirm(root: Path, draft: RunPlanDraft) -> dict[str, object]:
    """Report a pair only after VIPER verifies the run and independent benchmark."""
    result = execute_plan(root, draft)
    verified = api.verify_run(run=result.path, root=root)
    if (
        verified.status != "ok"
        or verified.run_id != draft.run_id
        or verified.run_status != "succeeded"
    ):
        raise RuntimeError(f"Run verification failed at {result.path}")
    record = json.loads(result.outputs["training_record"].read_bytes())
    seed = draft.experiment.replicates[draft.replicate]
    selected = record["selection"]
    best = max(record["history"], key=lambda row: row["metrics"]["pearson_delta"])
    config = variants()[draft.variant]
    expected_epochs = {
        "anchors": 0,
        "direct": 0,
        "frozen": config.teacher_initial_epochs,
    }.get(
        config.key_source,
        config.teacher_initial_epochs
        + config.teacher_refresh_epochs * record["completed_passes"],
    )
    if (
        record["seed"] != seed
        or record["architecture"]["key_source"] != config.key_source
        or len(record["teacher_history"]) != expected_epochs
        or record["teacher_objective"]
        != (config.teacher.objective if expected_epochs else None)
        or best["epoch"] != record["selected_epoch"]
        or best["metrics"]["pearson_delta"] != selected["value"]
        or selected["split"] != "tune"
        or selected["metric"] != "pearson_delta"
        or record["HOLD_outcome_access"] is not False
    ):
        raise ValueError("Training evidence differs from the selected VIPER replicate")
    confirmation = execution.benchmark(result.path, root=root)
    if confirmation.status != "verified":
        raise RuntimeError(
            f"Independent HOLD confirmation failed at {confirmation.path}"
        )
    (metric,) = confirmation.record.metrics
    if metric.metric_id != "pearson_delta" or not metric.matched:
        raise ValueError("Expected exact HOLD Pearson delta confirmation")
    return {
        "variant": draft.variant,
        "seed": seed,
        "epoch": record["selected_epoch"],
        "teacher_epochs": expected_epochs,
        "student_passes": record["completed_passes"],
        "run_id": verified.run_id,
        "benchmark": str(confirmation.path),
        "metric": "pearson_delta",
        "TUNE": selected["value"],
        "HOLD": metric.candidate_value,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--model-inputs", type=Path, required=True)
    parser.add_argument("--benchmark-inputs", type=Path, required=True)
    parser.add_argument("--variant", choices=tuple(variants()))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run and independently confirm each selected pair",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    with workflow(root):
        study, benchmark = prepare(root, args.model_inputs, args.benchmark_inputs)
        drafts = expand(
            study,
            benchmark=benchmark,
            compute=GPU,
            framework="torch",
            variants=(args.variant,) if args.variant else None,
            replicates=(f"seed_{args.seed}",) if args.seed is not None else None,
        )
        for draft in drafts:
            if args.execute:
                print(json.dumps(confirm(root, draft)), flush=True)
            else:
                print(STUDY, draft.variant, draft.replicate, "planned", flush=True)


if __name__ == "__main__":
    main()
