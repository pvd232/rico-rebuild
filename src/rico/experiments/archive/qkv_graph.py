"""Declare asymmetric QKV retrieval over frozen direct-SVD artifacts."""

from __future__ import annotations

from dataclasses import dataclass

from viper.authoring import (
    ExperimentDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.metrics import max
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.artifact_loaders.resume_state import load as load_resume_state
from rico.domain.hopfield.types import HopfieldEvaluationConfig
from rico.experiments.hopfield import (
    HOLD_PEARSON_DELTA,
    TUNE_CORRELATION,
    HopfieldEvaluationOutputs,
)
from rico.stages.hopfield import evaluate_hopfield
from rico.stages.qkv_graph import (
    QKVInferenceConfig,
    QKVTrainConfig,
    infer_qkv_graph,
    train_qkv_graph,
)


@dataclass(frozen=True, slots=True)
class QKVGraphSources:
    """Bind frozen descriptor/response artifacts and canonical scoring truth."""

    cluster64_descriptors: StageInputDraft
    response_targets: StageInputDraft
    response_targets_metadata: StageInputDraft
    scoring_truth: StageInputDraft
    benchmark_test: StageInputDraft


def declare_qkv_graph_experiment(
    sources: QKVGraphSources,
    *,
    config: QKVTrainConfig,
    experiment_id: str = "rico_rotation_free_cuda_v1_qkv",
) -> ExperimentDraft:
    """Train Q/K encoders without rebuilding any upstream direct-SVD artifact."""
    training = stage(
        train_qkv_graph,
        stage_id="train_qkv_graph",
        config=config,
        inputs={
            "cluster64_descriptors": sources.cluster64_descriptors,
            "response_targets": sources.response_targets,
            "response_targets_metadata": sources.response_targets_metadata,
        },
        outputs=StageOutputs.model_validate(
            {
                "model": output(
                    path="qkv/training/model.pt",
                    loader=load_path,
                    data_role="training",
                ),
                "resume_state": output(
                    path="qkv/training/resume_state.pt",
                    loader=load_resume_state,
                    data_role="training",
                ),
                "training_record": output(
                    path="qkv/training/training.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        metrics=(TUNE_CORRELATION,),
        objective=max(TUNE_CORRELATION),
    )

    inference = stage(
        infer_qkv_graph,
        stage_id="infer_qkv_graph",
        config=QKVInferenceConfig(
            device=config.device,
            fast_cuda=config.fast_cuda,
        ),
        inputs={
            "cluster64_descriptors": sources.cluster64_descriptors,
            "response_targets": sources.response_targets,
            "response_targets_metadata": sources.response_targets_metadata,
            "model": training.outputs["model"],
        },
        outputs=StageOutputs.model_validate(
            {
                "predictions": output(
                    path="qkv/inference/predictions.npz",
                    loader=load_path,
                    data_role="eval",
                ),
                "inference_record": output(
                    path="qkv/inference/inference.json",
                    loader=load_path,
                    data_role="eval",
                ),
            }
        ),
    )

    evaluation = stage(
        evaluate_hopfield,
        stage_id="evaluate_hopfield",
        config=HopfieldEvaluationConfig(),
        inputs={
            "model": training.outputs["model"],
            "test": sources.benchmark_test,
            "response_targets_metadata": sources.response_targets_metadata,
            "scoring_truth": sources.scoring_truth,
            "candidate_predictions": inference.outputs["predictions"],
        },
        outputs=HopfieldEvaluationOutputs.model_validate(
            {
                "predictions": output(
                    path="qkv/evaluation/candidate_hold_predictions.npz",
                    loader=load_path,
                    data_role="benchmark",
                ),
                "evaluation_report": output(
                    path="qkv/evaluation/pearson_delta.json",
                    loader=load_path,
                    data_role="benchmark",
                ),
            }
        ),
        metrics=(HOLD_PEARSON_DELTA,),
        objective=max(HOLD_PEARSON_DELTA),
        eval_id="qkv_graph",
        split_inputs=("scoring_truth",),
    )

    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "asymmetric_qk_frozen_values",
                stages=(training, inference, evaluation),
                estimator=training.outputs["model"],
            ),
        ),
        replicates=(replicate(seed=config.seed),),
    )
