"""Declare paired historical-loss and unified-loss Direct MIL experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from viper.authoring import (
    ExperimentDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.metrics import FloatComparator, MetricDependency, max, measure
from viper.outputs import OutputDraft, StageOutputs, TrainOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.artifact_loaders.resume_state import load as load_resume_state
from rico.stages.direct_mil import (
    DirectMILEvaluationConfig,
    DirectMILInferenceConfig,
    DirectMILPrepareConfig,
    DirectMILTrainingConfig,
    direct_mil_hold_pearson_delta,
    direct_mil_tune_coefficient_correlation,
    evaluate_direct_mil,
    infer_direct_mil_stage,
    prepare_direct_mil,
    train_direct_mil,
)

Artifact = StageInputDraft
OutputT = TypeVar("OutputT")

TUNE_CORRELATION = measure(direct_mil_tune_coefficient_correlation)
HOLD_PEARSON_DELTA = measure(
    direct_mil_hold_pearson_delta,
    dependencies=(
        MetricDependency(
            source="artifact",
            name="evaluation_report",
            data_role="benchmark",
        ),
    ),
    comparator=FloatComparator(mode="exact"),
)


class DirectMILPrepareOutputs(StageOutputs[OutputT], Generic[OutputT]):
    """Name prepared model arrays and preparation evidence."""

    prepared_arrays: OutputT
    preparation_record: OutputT


class DirectMILTrainOutputs(TrainOutputs[OutputT], Generic[OutputT]):
    """Name the selected checkpoint and training record."""

    training_record: OutputT


class DirectMILInferenceOutputs(StageOutputs[OutputT], Generic[OutputT]):
    """Name coefficient predictions and inference evidence."""

    predictions: OutputT
    inference_record: OutputT


class DirectMILEvaluationOutputs(StageOutputs[OutputT], Generic[OutputT]):
    """Name decoded predictions and evaluation report."""

    gene_predictions: OutputT
    evaluation_report: OutputT


@dataclass(frozen=True, slots=True)
class DirectMILSourceArtifacts:
    """Bind exact v1952/v1953 files used by the reconstruction."""

    proto_identity: Artifact
    gene_catalog: Artifact
    split_identity: Artifact
    coefficient_targets: Artifact
    hold_gene_shift: Artifact
    gene_family: Artifact
    protein_domains: Artifact
    subcellular: Artifact
    corum: Artifact
    pathway_hallmark: Artifact
    ppi_spectral: Artifact
    joung_tfatlas: Artifact
    global_control_scoring_truth: Artifact
    benchmark_test: Artifact

    def model_inputs(self) -> dict[str, Artifact]:
        """Return files visible to descriptor preparation and training."""
        return {
            "proto_identity": self.proto_identity,
            "gene_catalog": self.gene_catalog,
            "split_identity": self.split_identity,
            "coefficient_targets": self.coefficient_targets,
            "hold_gene_shift": self.hold_gene_shift,
            "gene_family": self.gene_family,
            "protein_domains": self.protein_domains,
            "subcellular": self.subcellular,
            "corum": self.corum,
            "pathway_hallmark": self.pathway_hallmark,
            "ppi_spectral": self.ppi_spectral,
            "joung_tfatlas": self.joung_tfatlas,
        }


def _variant(
    sources: DirectMILSourceArtifacts,
    *,
    variant_id: str,
    training_family_weight: float,
    device: Literal["cpu", "cuda"],
):
    model_inputs = sources.model_inputs()
    preparation = stage(
        prepare_direct_mil,
        stage_id="prepare_direct_mil",
        config=DirectMILPrepareConfig(),
        inputs=model_inputs,
        outputs=DirectMILPrepareOutputs[OutputDraft](
            prepared_arrays=output(
                path="direct_mil/preparation/model_arrays.npz",
                loader=load_path,
                data_role="training",
            ),
            preparation_record=output(
                path="direct_mil/preparation/preparation.json",
                loader=load_path,
                data_role="training",
            ),
        ),
    )
    training = stage(
        train_direct_mil,
        stage_id="train_direct_mil",
        config=DirectMILTrainingConfig(
            device=device,
            training_family_weight=training_family_weight,
        ),
        inputs={"prepared_arrays": preparation.outputs["prepared_arrays"]},
        outputs=DirectMILTrainOutputs[OutputDraft](
            model=output(
                path="direct_mil/training/accepted_student.pt",
                loader=load_path,
                data_role="training",
            ),
            resume_state=output(
                path="direct_mil/training/resume_state.pt",
                loader=load_resume_state,
                data_role="training",
            ),
            training_record=output(
                path="direct_mil/training/training.json",
                loader=load_path,
                data_role="training",
            ),
        ),
        metrics=(TUNE_CORRELATION,),
        objective=max(TUNE_CORRELATION),
    )
    inference = stage(
        infer_direct_mil_stage,
        stage_id="infer_direct_mil",
        config=DirectMILInferenceConfig(device=device),
        inputs={
            "prepared_arrays": preparation.outputs["prepared_arrays"],
            "model": training.outputs["model"],
        },
        outputs=DirectMILInferenceOutputs[OutputDraft](
            predictions=output(
                path="direct_mil/inference/coefficient_predictions.npz",
                loader=load_path,
                data_role="eval",
            ),
            inference_record=output(
                path="direct_mil/inference/inference.json",
                loader=load_path,
                data_role="eval",
            ),
        ),
    )
    evaluation = stage(
        evaluate_direct_mil,
        stage_id="evaluate_direct_mil",
        config=DirectMILEvaluationConfig(),
        inputs={
            "model": training.outputs["model"],
            "test": sources.benchmark_test,
            "prepared_arrays": preparation.outputs["prepared_arrays"],
            "predictions": inference.outputs["predictions"],
            "coefficient_targets": sources.coefficient_targets,
            "global_control_scoring_truth": sources.global_control_scoring_truth,
        },
        outputs=DirectMILEvaluationOutputs[OutputDraft](
            gene_predictions=output(
                path="direct_mil/evaluation/gene_predictions.npz",
                loader=load_path,
                data_role="benchmark",
            ),
            evaluation_report=output(
                path="direct_mil/evaluation/evaluation.json",
                loader=load_path,
                data_role="benchmark",
            ),
        ),
        metrics=(HOLD_PEARSON_DELTA,),
        objective=max(HOLD_PEARSON_DELTA),
        eval_id="direct_mil_unified_retrieval",
        split_inputs=("global_control_scoring_truth",),
    )
    return variant(
        variant_id,
        stages=(preparation, training, inference, evaluation),
        estimator=training.outputs["model"],
    )


def declare_direct_mil_experiment(
    sources: DirectMILSourceArtifacts,
    *,
    device: Literal["cpu", "cuda"] = "cuda",
    experiment_id: str = "k562_direct_mil_unified_retrieval_loss",
) -> ExperimentDraft:
    """Compare the historical training scorer with the unified scorer."""
    return experiment(
        experiment_id=experiment_id,
        variants=(
            _variant(
                sources,
                variant_id="historical_training_loss",
                training_family_weight=0.0,
                device=device,
            ),
            _variant(
                sources,
                variant_id="unified_training_loss",
                training_family_weight=12.0,
                device=device,
            ),
        ),
        replicates=(replicate(seed=123_460),),
    )
