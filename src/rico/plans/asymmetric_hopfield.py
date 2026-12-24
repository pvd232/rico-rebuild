"""Native Viper component graph for asymmetric Hopfield benchmarks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from viper.artifact_values import Artifact
from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.benchmark import BenchmarkDraft, benchmark
from viper.metrics import FloatComparator, MetricDependency, max, measure
from viper.outputs import OutputDraft, output
from viper.roles import DataRole

from rico.artifact_loaders.resume_state import load as load_resume
from rico.metrics.hopfield.measurements import (
    hopfield_objective,
    hopfield_selection_pearson,
)
from rico.metrics.pearson_delta import saved_pearson_delta
from rico.plans.mil import artifact as shared_artifact
from rico.stages.hopfield.config import (
    HopfieldCalibrationConfig,
    HopfieldEvalConfig,
    HopfieldTrainConfig,
)
from rico.stages.hopfield.family import (
    FamilySelectionConfig,
    TransferQueryConfig,
    select_family,
    select_transfer_family,
)
from rico.stages.hopfield.inference import (
    donor_memory,
    encode_queries,
    evaluate_hopfield,
)
from rico.stages.hopfield.inputs import assemble_inputs
from rico.stages.hopfield.preparation import (
    donor_key_geometry,
    loss_calibration,
    response_teacher,
)
from rico.stages.hopfield.training import train_encoder


def artifact(
    path: str, role: Literal["training", "validation", "benchmark"] = "validation"
) -> OutputDraft:
    # The imported historical bundle contains TUNE truth; keep conservative lineage roles.
    return shared_artifact(path, role)


def declare_hopfield_training(
    inputs: Mapping[str, StageInputDraft],
    *,
    config: HopfieldTrainConfig | None = None,
    family_scale: float = 1.0,
    transfer: TransferQueryConfig | None = None,
    recovered_axis: bool = False,
) -> tuple[tuple[StageDraft, ...], StageDraft, StageDraft, StageDraft]:
    """Assemble FIT geometry and declare the shared encoder training stages."""
    config = config or HopfieldTrainConfig()
    required = {"responses", "queries", "validation", "family", "split", "catalog"}
    if set(inputs) != required:
        raise ValueError(
            "Hopfield requires responses, queries, validation, family, split and catalog"
        )
    roots: Literal["any", "download"] = (
        "any" if recovered_axis or transfer is not None else "download"
    )
    if transfer is not None and family_scale != 1.0:
        raise ValueError("Transfer uses explicit target FIT standardization")
    selected = stage(
        select_family if transfer is None else select_transfer_family,
        stage_id="select_family" if transfer is None else "select_transfer_family",
        config=FamilySelectionConfig(scale=family_scale)
        if transfer is None
        else transfer,
        inputs={k: inputs[k] for k in ("family", "split", "catalog")},
        outputs={"family": artifact("family.pt")},
        file_access="declared",
        input_roots=roots,
        reuse="verified",
    )
    assembled = stage(
        assemble_inputs,
        stage_id="hopfield_inputs",
        inputs={
            **{k: inputs[k] for k in ("responses", "queries")},
            "family": selected.outputs["family"],
        },
        outputs={"fit_data": artifact("fit.pt"), "queries": artifact("queries.pt")},
        file_access="declared",
        input_roots=roots,
        reuse="verified",
    )
    fit, queries = assembled.outputs["fit_data"], assembled.outputs["queries"]
    validation = inputs["validation"]
    prefix = (selected, assembled)
    keys = stage(
        donor_key_geometry,
        stage_id="donor_key_geometry",
        config=config.keys,
        inputs={"fit_data": fit},
        outputs={"keys": artifact("keys.pt")},
        file_access="declared",
        input_roots=roots,
        reuse="verified",
    )
    teacher = stage(
        response_teacher,
        stage_id="response_teacher",
        config=config.teacher,
        inputs={"fit_data": fit},
        outputs={"teacher": artifact("teacher.pt")},
        file_access="declared",
        input_roots=roots,
        reuse="verified",
    )
    calibration = stage(
        loss_calibration,
        stage_id="loss_calibration",
        config=HopfieldCalibrationConfig.from_training(config),
        inputs={
            "fit_data": fit,
            "keys": keys.outputs["keys"],
            "teacher": teacher.outputs["teacher"],
        },
        outputs={"calibration": artifact("calibration.json")},
        file_access="declared",
        input_roots=roots,
        reuse="verified",
    )
    suffix, training, memory, encoded = declare_prepared_hopfield_training(
        {
            "fit_data": fit,
            "queries": queries,
            "validation": validation,
            "keys": keys.outputs["keys"],
            "teacher": teacher.outputs["teacher"],
            "calibration": calibration.outputs["calibration"],
        },
        config=config,
        input_roots=roots,
    )
    return ((*prefix, keys, teacher, calibration, *suffix), training, memory, encoded)


def declare_prepared_hopfield_training(
    inputs: Mapping[str, StageInputDraft],
    *,
    config: HopfieldTrainConfig,
    input_roots: Literal["any", "download"] = "download",
) -> tuple[tuple[StageDraft, ...], StageDraft, StageDraft, StageDraft]:
    """Train and encode from saved FIT tensors, teacher reference and calibration."""
    required = {"fit_data", "queries", "validation", "keys", "teacher", "calibration"}
    if set(inputs) != required:
        raise ValueError("Prepared Hopfield input names differ")
    fit, queries, validation = (
        inputs[name] for name in ("fit_data", "queries", "validation")
    )
    objective, selection = (
        measure(hopfield_objective),
        measure(hopfield_selection_pearson),
    )
    training = stage(
        train_encoder,
        stage_id="train_hopfield",
        config=config,
        inputs={
            "fit_data": fit,
            "queries": queries,
            "validation": validation,
            "keys": inputs["keys"],
            "teacher": inputs["teacher"],
            "calibration": inputs["calibration"],
        },
        outputs={
            "model": artifact("model.pt", "validation"),
            "resume_state": output(
                relative_path="resume.pt", loader=load_resume, data_role=DataRole.TUNE
            ),
            "predictions": artifact("tune_predictions.npz", "validation"),
            "selection": artifact("selection.json", "validation"),
        },
        computations=(objective, selection),
        objective=max(selection),
        file_access="declared",
        input_roots=input_roots,
        reuse="never",
    )
    memory = stage(
        donor_memory,
        stage_id="donor_memory",
        inputs={
            "model": training.outputs["model"],
            "fit_data": fit,
            "keys": inputs["keys"],
        },
        outputs={"memory": artifact("memory.pt", "validation")},
        file_access="declared",
        input_roots=input_roots,
        reuse="verified",
    )
    encoded = stage(
        encode_queries,
        stage_id="encode_queries",
        inputs={"model": training.outputs["model"], "queries": queries},
        outputs={"encoded_queries": artifact("queries.pt", "validation")},
        file_access="declared",
        input_roots=input_roots,
        reuse="verified",
    )
    return (
        (training, memory, encoded),
        training,
        memory,
        encoded,
    )


def declare_hopfield(
    experiment_id: str,
    inputs: Mapping[str, StageInputDraft],
    test: Artifact,
    truth: Artifact,
    *,
    preset: str = "expanded",
    config: HopfieldTrainConfig | None = None,
    prepared: bool = False,
) -> tuple[ExperimentDraft, BenchmarkDraft]:
    """Declare encoder training and exact independent HOLD benchmarking."""
    config = config or HopfieldTrainConfig()
    declare_training = (
        declare_prepared_hopfield_training if prepared else declare_hopfield_training
    )
    stages, training, memory, encoded = declare_training(inputs, config=config)
    metric = measure(
        saved_pearson_delta,
        dependencies=(
            MetricDependency(
                source="artifact", name="predictions", data_role=DataRole.BENCHMARK
            ),
        ),
        comparator=FloatComparator(mode="exact"),
    )
    evaluation = stage(
        evaluate_hopfield,
        stage_id="evaluate_hopfield",
        eval_id="hopfield_hold",
        config=HopfieldEvalConfig(),
        inputs={
            "model": training.outputs["model"],
            "memory": memory.outputs["memory"],
            "encoded_queries": encoded.outputs["encoded_queries"],
            "test": test,
            "scoring_truth": truth,
        },
        split_inputs=("scoring_truth",),
        outputs={"predictions": artifact("predictions.npz", "benchmark")},
        computations=(metric,),
        objective=max(metric),
        file_access="declared",
        input_roots="download",
        reuse="never",
    )
    study = experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                preset,
                stages=(*stages, evaluation),
                estimator=training.outputs["model"],
            ),
        ),
        replicates=(replicate(seed=config.seed),),
    )
    specification = benchmark(
        benchmark_id=experiment_id,
        eval_id="hopfield_hold",
        test=test,
        splits={"scoring_truth": truth},
        metrics=(metric,),
    )
    return study, specification
