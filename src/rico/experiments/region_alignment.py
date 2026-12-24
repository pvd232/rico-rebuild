"""Native, independently scored FIT fold experiment for region-only donor supervision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper import api, execution
from viper.artifact_values import Artifact
from viper.artifacts import artifact
from viper.authoring import experiment, input, plan, replicate, stage, variant
from viper.metrics import FloatComparator, MetricDependency, measure
from viper.outputs import output
from viper.roles import DataRole

from rico.commands.compute import GPU, run_study
from rico.domain.mil.fit_folds import OUTER_COUNTS
from rico.experiments.p7_process_ablation import preflight
from rico.experiments.p7_process_control import control_config
from rico.experiments.p7_published_fit import PREPARED, SOURCES
from rico.plans.mil import declare_training_pipeline
from rico.plans.model_inputs import read_references, write_references
from rico.stages.mil.config import MILTrainConfig
from rico.stages.mil.published_fit import (
    CELL_RESIDUAL_SHA,
    FitFoldConfig,
    prepare_fit_fold,
)
from rico.stages.mil.region_alignment import outer_pearson, score_region_fold

INTENT = Path("experiments/p7_process_ablation/intent/grouped.json")
WEIGHT = 0.1
SEEDS = (123464, 123465, 123466)


def alignment_config(seed: int, aligned: bool) -> MILTrainConfig:
    if seed not in SEEDS:
        raise ValueError("Unregistered replicate seed")
    base = control_config("learned_g", False, seed)
    return base.model_copy(
        update={
            "loss": base.loss.model_copy(
                update={"region_alignment": WEIGHT if aligned else 0.0}
            )
        }
    )


def prepare(
    root: Path, model_inputs: Path, source_dir: Path, fold: int, refs: Path
) -> None:
    bindings, _ = preflight(root, "grouped", model_inputs, INTENT)
    declaration = stage(
        prepare_fit_fold,
        stage_id=f"prepare_region_fit_fold_{fold}",
        config=FitFoldConfig(fold=fold, cell_residual_sha256=CELL_RESIDUAL_SHA),
        inputs={
            **{k: bindings[k] for k in ("response_data", "manifest")},
            **{
                k: input(
                    k, path=(source_dir / name).as_posix(), data_role=DataRole.TUNE
                )
                for k, (name, _) in SOURCES.items()
            },
        },
        outputs={
            **{
                k: output(
                    relative_path=k
                    + (
                        ".json"
                        if k == "manifest"
                        else ".npz"
                        if k == "tune_truth"
                        else ".pt"
                    ),
                    data_role=DataRole.TUNE,
                )
                for k in PREPARED
            },
            "outer_truth": output(
                relative_path="outer_truth.npz", data_role=DataRole.TEST
            ),
        },
        file_access="declared",
        reuse="never",
    )
    result = execution.run(
        plan(
            stage=declaration,
            output="response_data",
            framework="torch",
            compute=GPU,
            seed=123465,
        ),
        root=root,
    )
    if result.status != "succeeded" or api.verify_run(run=result.path).status != "ok":
        raise RuntimeError("FIT fold preparation did not verify")
    inputs = {k: result.outputs[k] for k in (*PREPARED, "outer_truth")}
    inputs.update({k: bindings[k] for k in ("annotations", "string_availability")})
    write_references(refs, {k: a.pointer for k, a in inputs.items()})


def verified_bindings(root: Path, refs: Path, fold: int) -> dict[str, Artifact]:
    mapping = read_references(refs)
    if set(mapping) != {*PREPARED, "outer_truth", "annotations", "string_availability"}:
        raise ValueError("Unexpected FIT fold artifact bindings")
    inputs = {k: artifact(p, root=root) for k, p in mapping.items()}
    scope = json.loads(inputs["manifest"].read_bytes())["scope"]
    count = OUTER_COUNTS[fold]
    if (
        scope.get("fit_fold") != fold
        or scope.get("original_tune_hold_outcomes_access") is not False
        or scope.get("hold_outcomes_in_training_inputs") is not False
        or (scope["fit"], scope["tune"], scope["scored_hold"], scope["context_only"])
        != (1703 - count - 82, 82, count, 354)
    ):
        raise ValueError("Fold source scope differs")
    return inputs


def run_pair(
    root: Path, refs: Path, fold: int, seed: int, aligned: bool, scores: Path
) -> None:
    inputs = verified_bindings(root, refs, fold)
    outer = inputs.pop("outer_truth")
    config = alignment_config(seed, aligned)
    stages, training, prepared = declare_training_pipeline(inputs, config)
    metric = measure(
        outer_pearson,
        dependencies=(
            MetricDependency(source="artifact", name="report", data_role=DataRole.TEST),
        ),
        comparator=FloatComparator(mode="exact"),
    )
    scoring = stage(
        score_region_fold,
        stage_id="score_region_outer_fold",
        inputs={
            **{k: prepared[k] for k in ("response_data", "manifest", "g_features")},
            "outer_truth": outer,
            "model": training.outputs["model"],
            "selection_predictions": training.outputs["selection_predictions"],
        },
        outputs={
            "report": output(relative_path="report.json", data_role=DataRole.TEST)
        },
        computations=(metric,),
        reuse="never",
        file_access="declared",
    )
    arm = "aligned" if aligned else "control"
    study = experiment(
        experiment_id=f"region_fold_{fold}_{seed}_{arm}",
        variants=(
            variant(
                arm, stages=(*stages, scoring), estimator=training.outputs["model"]
            ),
        ),
        replicates=(replicate(seed=seed),),
    )
    result = run_study(root, study, compute=GPU)
    verification = api.verify_run(run=result.path)
    if verification.status != "ok":
        raise RuntimeError("FIT score did not verify")
    report = json.loads(result.outputs["report"].read_bytes())
    report.update(
        run_id=verification.run_id,
        run_path=str(result.path.relative_to(root)),
        alignment_weight=config.loss.region_alignment,
    )
    scores.mkdir(parents=True, exist_ok=True)
    (scores / f"fold{fold}_{seed}_{arm}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        "FOLD_SCORE",
        fold,
        seed,
        arm,
        report["inner_pearson"],
        report["outer_pearson"],
        verification.run_id,
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--model-inputs", type=Path, required=True)
    parser.add_argument(
        "--source-dir", type=Path, default=Path("inputs/recovered/p7_published_source")
    )
    parser.add_argument("--fold", type=int, choices=range(3), required=True)
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.preflight:
        preflight(args.root, "grouped", args.model_inputs, INTENT)
        print(alignment_config(123465, True).model_dump_json(), flush=True)
        return
    if not args.refs.exists():
        prepare(args.root, args.model_inputs, args.source_dir, args.fold, args.refs)
    if args.prepare_only:
        return
    for seed in SEEDS if args.seed is None else (args.seed,):
        for aligned in (False, True):
            run_pair(args.root, args.refs, args.fold, seed, aligned, args.scores)


if __name__ == "__main__":
    main()
