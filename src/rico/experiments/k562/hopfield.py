"""Declare the source-derived v1938 Hopfield lifecycle graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from viper.authoring import (
    ExperimentDraft,
    StageDraftOutputRef,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.benchmark import RunArtifactDraft
from viper.metrics import FloatComparator, MetricDependency, max, measure
from viper.outputs import EvalOutputs, OutputDraft, StageOutputs, TrainOutputs, output
from viper.resume import load_resume_state

from rico.artifact_loaders.path_bundle import load as load_bundle
from rico.artifact_loaders.path_file import load as load_path
from rico.domain.k562.hopfield import (
    HopfieldConstructionConfig,
    HopfieldDiagnosticConfig,
    HopfieldEvaluationConfig,
    HopfieldInferenceConfig,
    HopfieldTrainingConfig,
)
from rico.stages.k562.hopfield import (
    construct_hopfield,
    diagnose_hopfield,
    evaluate_hopfield,
    hold_pearson_delta,
    infer_hopfield,
    train_hopfield,
    tune_coefficient_correlation,
)

Artifact = RunArtifactDraft | StageDraftOutputRef
OutputT = TypeVar("OutputT")


@dataclass(frozen=True, slots=True)
class HopfieldSourceArtifacts:
    """Bind every source-derived model and benchmark artifact used by H7."""

    core83: Artifact
    response40: Artifact
    family64: Artifact
    response_targets: Artifact
    response_targets_metadata: Artifact
    global_control_scoring_truth: Artifact
    original_phase1_predictions: Artifact | None = None
    mil_stack_bridge_predictions: Artifact | None = None

    def model_inputs(self) -> dict[str, Artifact]:
        """Return the complete artifact set visible to construction and training."""

        return {
            "core83": self.core83,
            "response40": self.response40,
            "family64": self.family64,
            "response_targets": self.response_targets,
            "response_targets_metadata": self.response_targets_metadata,
        }


class HopfieldConstructionOutputs(StageOutputs[OutputT], Generic[OutputT]):
    """Name the initialized encoder, memory, and construction record."""

    initialized_encoder: OutputT
    memory_layout: OutputT
    construction_record: OutputT


class HopfieldTrainingOutputs(TrainOutputs[OutputT], Generic[OutputT]):
    """Name the accepted model, resume state, and complete training evidence."""

    checkpoints: OutputT
    training_record: OutputT
    training_log: OutputT


class HopfieldInferenceOutputs(StageOutputs[OutputT], Generic[OutputT]):
    """Name ordered gene predictions and their retrieval summary."""

    predictions: OutputT
    attention: OutputT


class HopfieldEvaluationOutputs(EvalOutputs[OutputT], Generic[OutputT]):
    """Name evaluated candidate predictions and the PearsonDelta comparison."""

    evaluation_report: OutputT


TUNE_CORRELATION = measure(tune_coefficient_correlation)
HOLD_PEARSON_DELTA = measure(
    hold_pearson_delta,
    dependencies=(
        MetricDependency(
            source="artifact",
            name="evaluation_report",
            data_role="benchmark",
        ),
    ),
    comparator=FloatComparator(mode="exact"),
)


def declare_hopfield_experiment(
    sources: HopfieldSourceArtifacts,
    *,
    device: Literal["cpu", "cuda"] = "cpu",
) -> ExperimentDraft:
    """Connect explicit source artifacts through construction, train, and eval."""

    model_inputs = sources.model_inputs()
    construction = stage(
        construct_hopfield,
        stage_id="construct_hopfield",
        config=HopfieldConstructionConfig(),
        inputs=model_inputs,
        outputs=HopfieldConstructionOutputs[OutputDraft](
            initialized_encoder=output(
                path="hopfield/construction/initialized_encoder.pt",
                loader=load_path,
                data_role="training",
            ),
            memory_layout=output(
                path="hopfield/construction/memory_layout.npz",
                loader=load_path,
                data_role="training",
            ),
            construction_record=output(
                path="hopfield/construction/construction.json",
                loader=load_path,
                data_role="training",
            ),
        ),
        file_access="declared",
        input_roots="download",
    )
    training = stage(
        train_hopfield,
        stage_id="train_hopfield",
        config=HopfieldTrainingConfig(device=device),
        inputs={
            **model_inputs,
            "initialized_encoder": construction.outputs["initialized_encoder"],
        },
        outputs=HopfieldTrainingOutputs[OutputDraft](
            model=output(
                path="hopfield/training/accepted_encoder.pt",
                loader=load_path,
                data_role="training",
            ),
            resume_state=output(
                path="hopfield/training/resume_state.pt",
                loader=load_resume_state,
                data_role="training",
            ),
            checkpoints=output(
                path="hopfield/training/checkpoints",
                loader=load_bundle,
                data_role="training",
                kind="bundle",
            ),
            training_record=output(
                path="hopfield/training/training.json",
                loader=load_path,
                data_role="training",
            ),
            training_log=output(
                path="hopfield/training/training.jsonl",
                loader=load_path,
                data_role="training",
            ),
        ),
        metrics=(TUNE_CORRELATION,),
        objective=max(TUNE_CORRELATION),
        file_access="declared",
        input_roots="download",
    )
    inference = stage(
        infer_hopfield,
        stage_id="infer_hopfield",
        config=HopfieldInferenceConfig(device=device),
        inputs={
            **model_inputs,
            "model": training.outputs["model"],
        },
        outputs=HopfieldInferenceOutputs[OutputDraft](
            predictions=output(
                path="hopfield/inference/predictions.npz",
                loader=load_path,
                data_role="benchmark",
            ),
            attention=output(
                path="hopfield/inference/attention.json",
                loader=load_path,
                data_role="benchmark",
            ),
        ),
        file_access="declared",
        input_roots="download",
    )
    diagnostics = stage(
        diagnose_hopfield,
        stage_id="diagnose_hopfield",
        config=HopfieldDiagnosticConfig(),
        inputs={
            **model_inputs,
            "model": training.outputs["model"],
            "training_record": training.outputs["training_record"],
            "predictions": inference.outputs["predictions"],
            "attention": inference.outputs["attention"],
        },
        outputs=StageOutputs[OutputDraft](
            diagnostics=output(
                path="hopfield/diagnostics/diagnostics.json",
                loader=load_path,
                data_role="benchmark",
            )
        ),
        file_access="declared",
        input_roots="download",
    )
    evaluation_inputs = {
        "response_targets_metadata": sources.response_targets_metadata,
        "scoring_truth": sources.global_control_scoring_truth,
        "candidate_predictions": inference.outputs["predictions"],
    }
    if sources.original_phase1_predictions is not None:
        evaluation_inputs["original_phase1_predictions"] = (
            sources.original_phase1_predictions
        )
    if sources.mil_stack_bridge_predictions is not None:
        evaluation_inputs["mil_stack_bridge_predictions"] = (
            sources.mil_stack_bridge_predictions
        )
    evaluation = stage(
        evaluate_hopfield,
        stage_id="evaluate_hopfield",
        eval_id="hold_global_control",
        config=HopfieldEvaluationConfig(),
        inputs=evaluation_inputs,
        split_inputs=("scoring_truth",),
        outputs=HopfieldEvaluationOutputs[OutputDraft](
            predictions=output(
                path="hopfield/evaluation/candidate_hold_predictions.npz",
                loader=load_path,
                data_role="benchmark",
            ),
            evaluation_report=output(
                path="hopfield/evaluation/pearson_delta.json",
                loader=load_path,
                data_role="benchmark",
            ),
        ),
        metrics=(HOLD_PEARSON_DELTA,),
        objective=max(HOLD_PEARSON_DELTA),
        file_access="declared",
        input_roots="download",
    )
    return experiment(
        experiment_id="k562_hopfield_v1938_source_replay",
        variants=(
            variant(
                "family64_v1938",
                stages=(construction, training, inference, diagnostics, evaluation),
                estimator=evaluation.outputs["predictions"],
            ),
        ),
        replicates=(replicate(seed=123_457),),
    )
