"""Composable Viper artifact graph for the selected alternating MIL architecture."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.benchmark import BenchmarkDraft, RunArtifactDraft, benchmark
from viper.metrics import FloatComparator, MetricDependency, max, measure, min
from viper.outputs import EvalOutputs, OutputDraft, StageOutputs, TrainOutputs, output

from rico.artifact_loaders.path_file import load as load_file
from rico.artifact_loaders.resume_state import load as load_resume
from rico.metrics.mil.measurements import mil_objective
from rico.metrics.pearson_delta import pearson_delta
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


class MILTrainingOutputs(TrainOutputs[OutputDraft]):
    training_snapshot: OutputDraft
    training_record: OutputDraft
    selection_predictions: OutputDraft


class CellTeacherOutputs(TrainOutputs[OutputDraft]):
    predictions: OutputDraft


def artifact(
    path: str, role: Literal["training", "validation", "eval", "benchmark"] = "training"
) -> OutputDraft:
    return output(path=path, loader=load_file, data_role=role)


def declare_training_pipeline(
    inputs: Mapping[str, StageInputDraft],
    config: MILTrainConfig,
) -> tuple[tuple[StageDraft, ...], StageDraft, dict[str, StageInputDraft]]:
    """Build preparation, initial teacher, and coupled predictor/teacher stages."""
    component_inputs = {
        k: inputs[k] for k in ("response_data", "dependency", "manifest")
    }
    response = stage(
        response_coordinates,
        stage_id="response_coordinates",
        inputs=component_inputs,
        outputs=StageOutputs(
            response_components=artifact("response_components.pt", "validation")
        ),
        file_access="declared",
        input_roots="download",
        reuse="verified",
    )
    controls = stage(
        predict_control_state,
        stage_id="predict_control_state",
        inputs=component_inputs,
        outputs=StageOutputs(
            control_components=artifact("control_components.pt", "validation")
        ),
        file_access="declared",
        input_roots="download",
        reuse="verified",
    )
    if config.teacher_initial_epochs != 25:
        raise ValueError("The selected recipe requires 25 initial teacher epochs")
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
        outputs=StageOutputs(geometry=artifact("proxy_geometry.pt", "validation")),
        file_access="declared",
        input_roots="download",
        reuse="verified",
    )
    teacher_metric = measure(
        reconstruction_mse,
        dependencies=(
            MetricDependency(
                source="artifact", name="predictions", data_role="validation"
            ),
        ),
        comparator=FloatComparator(mode="exact"),
    )
    teacher = stage(
        initialize_cell_teacher,
        stage_id="initialize_cell_teacher",
        config=CellTeacherConfig(seed=config.seed),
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
        outputs=CellTeacherOutputs(
            model=artifact("teacher.pt", "validation"),
            resume_state=output(
                path="teacher_resume.pt", loader=load_resume, data_role="validation"
            ),
            predictions=artifact("teacher_reconstruction.npz", "validation"),
        ),
        metrics=(teacher_metric,),
        objective=min(teacher_metric),
        file_access="declared",
        input_roots="download",
        reuse="verified",
    )
    stages.extend((geometry, teacher))
    inputs = {
        **inputs,
        "teacher": teacher.outputs["model"],
        "proxy_geometry": geometry.outputs["geometry"],
    }
    loss = measure(mil_objective)
    training = stage(
        train_mil,
        stage_id="train_shared_program",
        config=config,
        inputs=inputs,
        outputs=MILTrainingOutputs(
            model=artifact("training/model.pt", "validation"),
            resume_state=output(
                path="training/resume.pt", loader=load_resume, data_role="validation"
            ),
            training_snapshot=artifact("training/snapshot.pt", "validation"),
            training_record=artifact("training/training.json", "validation"),
            selection_predictions=artifact(
                "training/tune_predictions.npz", "validation"
            ),
        ),
        metrics=(loss,),
        objective=min(loss),
        file_access="declared",
        input_roots="download",
        reuse="never",
    )
    stages.append(training)
    return tuple(stages), training, inputs


def declare_mil(
    experiment_id: str,
    inputs: Mapping[str, StageInputDraft],
    test: RunArtifactDraft,
    truth: RunArtifactDraft,
    config: MILTrainConfig,
) -> tuple[ExperimentDraft, BenchmarkDraft]:
    stages, training, prepared = declare_training_pipeline(inputs, config)
    metric = measure(
        pearson_delta,
        dependencies=(
            MetricDependency(
                source="artifact", name="predictions", data_role="benchmark"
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
        outputs=EvalOutputs[OutputDraft](
            predictions=artifact("evaluation/predictions.npz", "benchmark")
        ),
        metrics=(metric,),
        objective=max(metric),
        file_access="declared",
        input_roots="download",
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
