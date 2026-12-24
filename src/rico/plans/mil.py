"""Composable Viper artifact graph for the selected alternating MIL architecture."""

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
from viper.metrics import FloatComparator, MetricDependency, max, measure, min
from viper.outputs import OutputDraft, output
from viper.roles import DataRole

from rico.artifact_loaders.resume_state import load as load_resume
from rico.metrics.mil.measurements import MILObjectiveConfig, mil_objective
from rico.metrics.pearson_delta import pearson_delta, saved_pearson_delta
from rico.metrics.reconstruction_mse import reconstruction_mse
from rico.stages.mil import (
    ResponseEvalConfig,
    evaluate_response,
    train_mil,
)
from rico.stages.mil.config import CellTeacherConfig, MILTrainConfig
from rico.stages.mil.control import predict_control_state
from rico.stages.mil.preparation import (
    canonical_proxy_geometry,
)
from rico.stages.mil.response import response_coordinates
from rico.stages.mil.teacher import initialize_cell_teacher


def artifact(
    path: str, role: Literal["training", "validation", "eval", "benchmark"] = "training"
) -> OutputDraft:
    """Assign a scientific role to a saved output of the shared training pipeline."""
    roles = {
        "training": DataRole.TRAIN,
        "validation": DataRole.TUNE,
        "eval": DataRole.TEST,
        "benchmark": DataRole.BENCHMARK,
    }
    return output(relative_path=path, data_role=roles[role])


def declare_training_pipeline(
    inputs: Mapping[str, StageInputDraft],
    config: MILTrainConfig,
) -> tuple[tuple[StageDraft, ...], StageDraft, dict[str, StageInputDraft]]:
    """Build preparation, initial teacher, and coupled predictor/teacher stages."""
    roots: Literal["any", "download"] = (
        "any" if config.program_fields == 6 else "download"
    )
    component_inputs = {
        k: inputs[k] for k in ("response_data", "dependency", "manifest")
    }
    response = stage(
        response_coordinates,
        stage_id="response_coordinates",
        inputs=component_inputs,
        outputs={
            "response_components": artifact("response_components.pt", "validation")
        },
        file_access="declared",
        input_roots=roots,
        reuse="verified",
    )
    controls = stage(
        predict_control_state,
        stage_id="predict_control_state",
        inputs=component_inputs,
        outputs={"control_components": artifact("control_components.pt", "validation")},
        file_access="declared",
        input_roots=roots,
        reuse="verified",
    )
    stages = [response, controls]
    inputs = {
        **inputs,
        "response_components": response.outputs["response_components"],
        "control_components": controls.outputs["control_components"],
    }
    geometry = stage(
        canonical_proxy_geometry,
        stage_id="canonical_proxy_geometry",
        inputs={
            k: inputs[k]
            for k in (
                "response_data",
                "dependency",
                "manifest",
                "response_components",
            )
            if k in inputs
        },
        outputs={"geometry": artifact("proxy_geometry.pt", "validation")},
        file_access="declared",
        input_roots=roots,
        reuse="verified",
    )
    teacher_metric = measure(reconstruction_mse)
    teacher = stage(
        initialize_cell_teacher,
        stage_id="initialize_cell_teacher",
        config=CellTeacherConfig(
            seed=config.seed,
            epochs=config.teacher_initial_epochs,
            teacher=config.teacher,
        ),
        inputs={
            k: inputs[k]
            for k in (
                "response_data",
                "dependency",
                "cell_pool",
                "manifest",
                "response_components",
                "control_components",
            )
        },
        outputs={
            "model": artifact("teacher.pt", "validation"),
            "resume_state": output(
                relative_path="teacher_resume.pt",
                loader=load_resume,
                data_role=DataRole.TUNE,
            ),
            "predictions": artifact("teacher_reconstruction.npz", "validation"),
        },
        computations=(teacher_metric,),
        objective=min(teacher_metric),
        file_access="declared",
        input_roots=roots,
        reuse="verified",
    )
    stages.extend((geometry, teacher))
    inputs = {
        **inputs,
        "teacher": teacher.outputs["model"],
        "proxy_geometry": geometry.outputs["geometry"],
    }
    loss = measure(mil_objective, config=MILObjectiveConfig(loss=config.loss))
    selection = measure(pearson_delta)
    training = stage(
        train_mil,
        stage_id="train_shared_program",
        config=config,
        inputs=inputs,
        outputs={
            "model": artifact("training/model.pt", "validation"),
            "resume_state": output(
                relative_path="training/resume.pt",
                loader=load_resume,
                data_role=DataRole.TUNE,
            ),
            "training_snapshot": artifact("training/snapshot.pt", "validation"),
            "training_record": artifact("training/training.json", "validation"),
            "selection_predictions": artifact(
                "training/tune_predictions.npz", "validation"
            ),
        },
        computations=(loss, selection),
        objective=max(selection),
        file_access="declared",
        input_roots=roots,
        reuse="never",
    )
    stages.append(training)
    return tuple(stages), training, inputs


def declare_mil(
    experiment_id: str,
    inputs: Mapping[str, StageInputDraft],
    test: Artifact,
    truth: Artifact,
    config: MILTrainConfig,
) -> tuple[ExperimentDraft, BenchmarkDraft]:
    stages, training, prepared = declare_training_pipeline(inputs, config)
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
        evaluate_response,
        stage_id="evaluate_response",
        eval_id="response_hold",
        config=ResponseEvalConfig(split="hold"),
        inputs={
            **{k: prepared[k] for k in ("response_data", "manifest")},
            "model": training.outputs["model"],
            "test": test,
            "scoring_truth": truth,
        },
        split_inputs=("scoring_truth",),
        outputs={"predictions": artifact("evaluation/predictions.npz", "benchmark")},
        computations=(metric,),
        objective=max(metric),
        file_access="declared",
        input_roots="any" if config.program_fields == 6 else "download",
        reuse="never",
    )
    study = experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                experiment_id,
                stages=(*stages, evaluation),
                estimator=training.outputs["model"],
            ),
        ),
        replicates=(replicate(seed=config.seed),),
    )
    specification = benchmark(
        benchmark_id=experiment_id,
        eval_id="response_hold",
        test=test,
        splits={"scoring_truth": truth},
        metrics=(metric,),
    )
    return study, specification
