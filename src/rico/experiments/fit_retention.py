"""Matched FIT-only reliability-ranked cohort exclusion and size control."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import Field
from viper import api, execution
from viper.artifact_values import Artifact, Readable
from viper.artifacts import artifact, artifact_reference
from viper.authoring import (
    StageInputDraft,
    experiment,
    input,
    plan,
    replicate,
    stage,
    variant,
)
from viper.metrics import FloatComparator, MetricDependency, measure, metric
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from rico.commands.compute import GPU, run_study
from rico.domain.mil.fit_folds import FOLD_HASHES, SEEDS
from rico.domain.mil.serialization import file_sha256
from rico.experiments.masked_proxy_reliability import control_packet
from rico.experiments.region_alignment import alignment_config
from rico.hashing import ordered_strings_sha256
from rico.plans.mil import declare_training_pipeline
from rico.stages.mil.published_fit import (
    CELL_RESIDUAL_SHA,
    FitFoldConfig,
    prepare_bank,
    read_partition,
)
from rico.stages.mil.region_alignment import score_region_fold

Arm = Literal["published", "top_half", "random_half", "additional"]
TrialArm = Literal[
    "published",
    "top_half",
    "random_half",
    "additional",
    "mean_published",
    "mean_full",
    "global_fixed_basis",
    "global_refit_basis",
]
ARMS: tuple[Arm, ...] = ("published", "top_half", "random_half")
SOURCE_REPORT = "e7ca83ef126e25f694f4b2e9033bdf381b3845a1970f3002a1290514edaf2231"
PARENT_FILES = (
    "response_data",
    "manifest",
    "population_responses",
    "cell_residuals",
    "residual_atlas",
)
PREPARED = (
    "response_data",
    "dependency",
    "cell_pool",
    "tune_truth",
    "manifest",
    "outer_truth",
)


class FitRetentionConfig(FitFoldConfig):
    arm: Arm
    selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def retained_membership(
    packet: dict[str, Any], published: set[str], fold: int, arm: Arm
) -> tuple[str, ...]:
    if packet["fold"] != fold or packet["source_report_sha256"] != SOURCE_REPORT:
        raise ValueError("Selection source differs")
    fit = packet["fit"]
    if ordered_strings_sha256(fit) != FOLD_HASHES[fold][0]:
        raise ValueError("Selection FIT identity differs")
    additional = [p for p in fit if p not in published]
    values = packet["reliability"]
    if set(values) != set(additional):
        raise ValueError(
            "Expected one reliability per additional training perturbation"
        )
    if not all(isinstance(v, (int, float)) and -1 <= v <= 1 for v in values.values()):
        raise ValueError("Nonfinite or invalid split-half correlation")
    count = (len(additional) + 1) // 2
    if arm == "additional":
        return tuple(additional)
    if arm == "published":
        keep = set()
    elif arm == "top_half":
        keep = set(sorted(additional, key=lambda p: (-values[p], p))[:count])
    else:
        keep = set(
            sorted(
                additional,
                key=lambda p: hashlib.sha256(
                    f"retention-random-v1:{fold}:{p}".encode()
                ).digest(),
            )[:count]
        )
    return tuple(p for p in fit if p in published or p in keep)


@build(config=FitRetentionConfig)
def prepare_retained_fit(context: StageContext[FitRetentionConfig]) -> None:
    config = context.config
    selection = context.input_file("selection")
    if file_sha256(selection) != config.selection_sha256:
        raise ValueError("Selection receipt differs")
    packet = json.loads(selection.read_text())
    published = set(read_partition(context.input_file("partitions").read_bytes()).fit)
    retained = retained_membership(packet, published, config.fold, config.arm)
    prepare_bank(
        {k: context.input_file(k) for k in PARENT_FILES},
        context.outputs,
        config.cell_residual_sha256,
        device="cuda",
        fold=config.fold,
        retained_fit=retained,
    )
    path = context.outputs["manifest"]
    manifest = json.loads(path.read_text())
    manifest["scope"]["retention_arm"] = config.arm
    manifest["scope"]["retention_selection_sha256"] = config.selection_sha256
    manifest["scope"]["published_count"] = sum(p in published for p in retained)
    manifest["scope"]["additional_count"] = sum(p not in published for p in retained)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


@metric(metric_id="fit_retention_outer_pearson_delta")
def outer_score(report: Readable) -> float:
    return float(json.loads(report.read_text())["outer_pearson"])


def prepare(
    root: Path, source: Path, fold: int, arm: Arm
) -> dict[str, StageInputDraft]:
    selection = source / "selection.json"
    config = FitRetentionConfig(
        fold=fold,
        arm=arm,
        cell_residual_sha256=CELL_RESIDUAL_SHA,
        selection_sha256=file_sha256(selection),
    )
    local = {
        k: input(
            k,
            path=(source / (k + ext)).relative_to(root).as_posix(),
            data_role=DataRole.TUNE,
        )
        for k, ext in zip(
            PARENT_FILES, (".pt", ".json", ".npz", ".npy", ".h5ad"), strict=True
        )
    }
    local["selection"] = input(
        "selection",
        path=selection.relative_to(root).as_posix(),
        data_role=DataRole.TRAIN,
    )
    local["partitions"] = input(
        "partitions",
        path="configs/inputs/txpert_partition.json",
        data_role=DataRole.TRAIN,
    )
    declaration = stage(
        prepare_retained_fit,
        stage_id=f"prepare_retention_{fold}_{arm}",
        config=config,
        inputs=local,
        outputs={
            k: output(
                relative_path=k
                + (
                    ".json"
                    if k == "manifest"
                    else ".npz"
                    if k.endswith("truth")
                    else ".pt"
                ),
                data_role=DataRole.TEST if k == "outer_truth" else DataRole.TUNE,
            )
            for k in PREPARED
        },
        reuse="verified",
        file_access="declared",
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
    checked = api.verify_run(run=result.path)
    if result.status != "succeeded" or checked.status != "ok":
        raise RuntimeError("Retention bank did not verify")
    manifest = json.loads(result.outputs["manifest"].read_bytes())
    scope = manifest["scope"]
    control, _ = control_packet(root, fold, 123465)
    if (
        scope["retention_arm"] != arm
        or scope["fit_fold"] != fold
        or file_sha256(result.outputs["outer_truth"]) != control["outer_truth_sha256"]
    ):
        raise ValueError("Outer truth or restricted FIT preparation differs")
    for key in ("response_data", "dependency", "cell_pool", "tune_truth"):
        if file_sha256(result.outputs[key]) != manifest["files"][key]["sha256"]:
            raise ValueError("Prepared output differs")
    print(
        "RETENTION_BANK",
        fold,
        arm,
        scope["fit"],
        scope["published_count"],
        scope["additional_count"],
        checked.run_id,
        flush=True,
    )
    bindings = {k: cast(StageInputDraft, result.outputs[k]) for k in PREPARED}
    for key, ext in (("annotations", ".npz"), ("string_availability", ".json")):
        bindings[key] = input(
            key,
            path=(source / (key + ext)).relative_to(root).as_posix(),
            data_role=DataRole.TRAIN,
        )
    return bindings


def run_one(
    root: Path,
    inputs: dict[str, StageInputDraft],
    fold: int,
    arm: TrialArm,
    seed: int,
    scores: Path,
    *,
    study_prefix: str = "fit_retention",
    matched_control: dict[str, Any] | None = None,
) -> None:
    bindings = dict(inputs)
    outer = bindings.pop("outer_truth")
    config = alignment_config(seed, False)
    stages, training, prepared = declare_training_pipeline(bindings, config)
    scoring = stage(
        score_region_fold,
        stage_id="score_retention_outer_fold",
        inputs={
            **{k: prepared[k] for k in ("response_data", "manifest", "g_features")},
            "outer_truth": outer,
            "model": training.outputs["model"],
            "selection_predictions": training.outputs["selection_predictions"],
        },
        outputs={
            "report": output(relative_path="report.json", data_role=DataRole.TEST)
        },
        computations=(
            measure(
                outer_score,
                dependencies=(
                    MetricDependency(
                        source="artifact", name="report", data_role=DataRole.TEST
                    ),
                ),
                comparator=FloatComparator(mode="exact"),
            ),
        ),
        reuse="never",
        file_access="declared",
    )
    study = experiment(
        experiment_id=f"{study_prefix}_{fold}_{arm}_{seed}",
        variants=(
            variant(
                arm, stages=(*stages, scoring), estimator=training.outputs["model"]
            ),
        ),
        replicates=(replicate(seed=seed),),
    )
    result = run_study(root, study, compute=GPU)
    checked = api.verify_run(run=result.path)
    if checked.status != "ok":
        raise RuntimeError("Retention score did not verify")
    native_report = result.outputs["report"]
    report = json.loads(native_report.read_bytes())
    control, _ = control_packet(root, fold, seed)
    if matched_control is not None:
        if (
            matched_control["outer_truth_sha256"] != control["outer_truth_sha256"]
            or matched_control["perts"] != control["perts"]
            or matched_control["seed"] != seed
        ):
            raise ValueError("Matched comparison control differs")
        control = matched_control
    if (
        report["perts"] != control["perts"]
        or report["outer_truth_sha256"] != control["outer_truth_sha256"]
        or report["original_tune_hold_access"]
    ):
        raise ValueError("Fixed outer evaluation differs")
    native_training = artifact(
        result.path, "training_record", stage="train_shared_program", root=root
    )
    record = json.loads(native_training.read_bytes())
    model = artifact(result.path, "model", stage="train_shared_program", root=root)
    manifest = json.loads(cast(Artifact, bindings["manifest"]).read_bytes())
    scope = manifest["scope"]
    per = report["measurements"]["on"]["pearson"]
    published = set(
        read_partition((root / "configs/inputs/txpert_partition.json").read_bytes()).fit
    )
    p = [v for n, v in zip(report["perts"], per, strict=True) if n in published]
    a = [v for n, v in zip(report["perts"], per, strict=True) if n not in published]
    report.update(
        run_id=checked.run_id,
        run_path=str(result.path.relative_to(root)),
        arm=arm,
        retained_fraction=(
            0.0
            if arm in ("published", "mean_published")
            else 1.0
            if arm
            in ("additional", "mean_full", "global_fixed_basis", "global_refit_basis")
            else 0.5
        ),
        retained_fit=scope["fit"],
        published_count=scope["published_count"],
        additional_count=scope["additional_count"],
        published_pearson=sum(p) / len(p),
        extra_pearson=sum(a) / len(a),
        control_run=control["run_id"],
        control_pearson=control["outer_pearson"],
    )
    native = {}
    for name, value in (
        ("report", native_report),
        ("training", native_training),
        ("model", model),
    ):
        pointer = value.pointer
        ref = artifact_reference(pointer.run, pointer.artifact, root=root)
        native[name] = dict(
            pointer=pointer.model_dump(mode="json"), sha256=ref.sha256, bytes=ref.bytes
        )
    scores.mkdir(parents=True, exist_ok=True)
    stem = f"fold{fold}_{arm}_{seed}"
    for name, value in (("score", report), ("training", record)):
        (scores / f"{stem}_{name}.json").write_text(json.dumps(value, indent=2) + "\n")
    (scores / f"{stem}_receipt.json").write_text(
        json.dumps(dict(run_id=checked.run_id, verified=True, native=native), indent=2)
        + "\n"
    )
    print(
        "RETENTION_SCORE",
        fold,
        arm,
        seed,
        report["inner_pearson"],
        report["outer_pearson"],
        report["published_pearson"],
        report["extra_pearson"],
        checked.run_id,
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(3), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    source = args.source.resolve()
    arm = cast(Arm, args.arm)
    bindings = prepare(root, source, args.fold, arm)
    for seed in SEEDS if args.seed is None else (args.seed,):
        run_one(root, bindings, args.fold, arm, seed, args.scores)


if __name__ == "__main__":
    main()
