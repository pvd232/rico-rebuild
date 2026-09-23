"""Declare the faithful current-stack Direct MIL replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from viper.authoring import (
    ExperimentDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.metrics import FloatComparator, MetricDependency, max
from viper.outputs import OutputDraft, StageOutputs, TrainOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.artifact_loaders.resume_state import load as load_resume_state
from rico.stages.direct_mil_exact import (
    DirectMILExactEvaluationConfig,
    DirectMILExactInferenceConfig,
    DirectMILExactTrainingConfig,
    direct_mil_exact_hold_pearson_delta,
    direct_mil_exact_tune_coefficient_correlation,
    evaluate_direct_mil_exact,
    infer_direct_mil_exact_stage,
    train_direct_mil_exact,
)

from viper.metrics import measure

OutputT = TypeVar("OutputT")

TUNE_CORRELATION = measure(direct_mil_exact_tune_coefficient_correlation)
HOLD_PEARSON_DELTA = measure(
    direct_mil_exact_hold_pearson_delta,
    dependencies=(
        MetricDependency(
            source="artifact",
            name="evaluation_report",
            data_role="benchmark",
        ),
    ),
    comparator=FloatComparator(mode="exact"),
)


class DirectMILExactTrainOutputs(TrainOutputs[OutputT], Generic[OutputT]):
    """Name exact replay training artifacts."""

    training_record: OutputT


@dataclass(frozen=True, slots=True)
class DirectMILExactSources:
    """Bind current inputs used by the exact architecture replay."""

    core83: StageInputDraft
    response40: StageInputDraft
    family64: StageInputDraft
    coefficient_targets: StageInputDraft
    response_coordinates: StageInputDraft
    control_state: StageInputDraft
    hold_gene_shift: StageInputDraft
    global_control_scoring_truth: StageInputDraft
    benchmark_test: StageInputDraft


def declare_direct_mil_exact_experiment(
    sources: DirectMILExactSources,
    *,
    experiment_id: str = "k562_direct_mil_exact_live_replay",
) -> ExperimentDraft:
    """Train the historical active graph entirely on current RICO geometry."""
    training = stage(
        train_direct_mil_exact,
        stage_id="train_direct_mil_exact",
        config=DirectMILExactTrainingConfig(device="cuda"),
        inputs={
            "core83": sources.core83,
            "response40": sources.response40,
            "family64": sources.family64,
            "coefficient_targets": sources.coefficient_targets,
            "response_coordinates": sources.response_coordinates,
            "control_state": sources.control_state,
        },
        outputs=DirectMILExactTrainOutputs[OutputDraft](
            model=output(
                path="direct_mil_exact/training/checkpoint.pt",
                loader=load_path,
                data_role="training",
            ),
            resume_state=output(
                path="direct_mil_exact/training/resume_state.pt",
                loader=load_resume_state,
                data_role="training",
            ),
            training_record=output(
                path="direct_mil_exact/training/training.json",
                loader=load_path,
                data_role="training",
            ),
        ),
        metrics=(TUNE_CORRELATION,),
        objective=max(TUNE_CORRELATION),
    )

    inference = stage(
        infer_direct_mil_exact_stage,
        stage_id="infer_direct_mil_exact",
        config=DirectMILExactInferenceConfig(device="cuda"),
        inputs={
            "model": training.outputs["model"],
            "family64": sources.family64,
        },
        outputs=StageOutputs.model_validate(
            {
                "predictions": output(
                    path="direct_mil_exact/inference/coefficient_predictions.npz",
                    loader=load_path,
                    data_role="eval",
                ),
                "inference_record": output(
                    path="direct_mil_exact/inference/inference.json",
                    loader=load_path,
                    data_role="eval",
                ),
            }
        ),
    )

    evaluation = stage(
        evaluate_direct_mil_exact,
        stage_id="evaluate_direct_mil_exact",
        config=DirectMILExactEvaluationConfig(),
        inputs={
            "model": training.outputs["model"],
            "test": sources.benchmark_test,
            "predictions": inference.outputs["predictions"],
            "coefficient_targets": sources.coefficient_targets,
            "hold_gene_shift": sources.hold_gene_shift,
            "global_control_scoring_truth": sources.global_control_scoring_truth,
        },
        outputs=StageOutputs.model_validate(
            {
                "gene_predictions": output(
                    path="direct_mil_exact/evaluation/gene_predictions.npz",
                    loader=load_path,
                    data_role="benchmark",
                ),
                "evaluation_report": output(
                    path="direct_mil_exact/evaluation/evaluation.json",
                    loader=load_path,
                    data_role="benchmark",
                ),
            }
        ),
        metrics=(HOLD_PEARSON_DELTA,),
        objective=max(HOLD_PEARSON_DELTA),
        eval_id="direct_mil_exact_live_replay",
        split_inputs=("global_control_scoring_truth",),
    )

    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "exact_live_replay",
                stages=(training, inference, evaluation),
                estimator=training.outputs["model"],
            ),
        ),
        replicates=(replicate(seed=123_460),),
    )
