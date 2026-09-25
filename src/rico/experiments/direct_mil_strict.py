"""Declare the strict pinned-input 176-D one-student Direct MIL experiment."""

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
from viper.metrics import max
from viper.outputs import OutputDraft, StageOutputs, TrainOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.artifact_loaders.resume_state import load as load_resume_state
from rico.experiments.direct_mil import HOLD_PEARSON_DELTA, TUNE_CORRELATION
from rico.stages.direct_mil import (
    DirectMILInferenceConfig,
    DirectMILTrainingConfig,
    infer_direct_mil_stage,
    train_direct_mil,
)
from rico.stages.direct_mil_strict import (
    StrictDirectMILEvaluationConfig,
    StrictDirectMILPrepareConfig,
    evaluate_strict_direct_mil,
    prepare_strict_direct_mil,
)

OutputT=TypeVar("OutputT")


class StrictPrepareOutputs(StageOutputs[OutputT],Generic[OutputT]):
    prepared_arrays: OutputT
    preparation_record: OutputT


class StrictTrainOutputs(TrainOutputs[OutputT],Generic[OutputT]):
    training_record: OutputT


class StrictInferenceOutputs(StageOutputs[OutputT],Generic[OutputT]):
    predictions: OutputT
    inference_record: OutputT


class StrictEvaluationOutputs(StageOutputs[OutputT],Generic[OutputT]):
    predictions: OutputT
    evaluation_report: OutputT


@dataclass(frozen=True,slots=True)
class StrictDirectMILSources:
    family_axes: StageInputDraft
    gene_family: StageInputDraft
    protein_domains: StageInputDraft
    subcellular: StageInputDraft
    corum: StageInputDraft
    pathway_hallmark: StageInputDraft
    ppi_spectral: StageInputDraft
    ppi_union: StageInputDraft
    ppr_src: StageInputDraft
    ppr_snk: StageInputDraft
    ripple: StageInputDraft
    response_bundle: StageInputDraft
    ctrl19: StageInputDraft
    global_control_scoring_truth: StageInputDraft
    benchmark_test: StageInputDraft


def declare_strict_direct_mil_experiment(
    sources: StrictDirectMILSources,
    *,
    experiment_id: str="k562_direct_mil_strict_176d_viper",
)->ExperimentDraft:
    prepare_stage=stage(
        prepare_strict_direct_mil,
        stage_id="prepare_strict_direct_mil",
        config=StrictDirectMILPrepareConfig(),
        inputs={
            "family_axes":sources.family_axes,
            "gene_family":sources.gene_family,
            "protein_domains":sources.protein_domains,
            "subcellular":sources.subcellular,
            "corum":sources.corum,
            "pathway_hallmark":sources.pathway_hallmark,
            "ppi_spectral":sources.ppi_spectral,
            "ppi_union":sources.ppi_union,
            "ppr_src":sources.ppr_src,
            "ppr_snk":sources.ppr_snk,
            "ripple":sources.ripple,
            "response_bundle":sources.response_bundle,
            "ctrl19":sources.ctrl19,
        },
        outputs=StrictPrepareOutputs[OutputDraft](
            prepared_arrays=output(
                path="direct_mil_strict/preparation/model_arrays.npz",
                loader=load_path,
                data_role="training",
            ),
            preparation_record=output(
                path="direct_mil_strict/preparation/preparation.json",
                loader=load_path,
                data_role="training",
            ),
        ),
    )
    train_stage=stage(
        train_direct_mil,
        stage_id="train_strict_direct_mil",
        config=DirectMILTrainingConfig(
            device="cuda",
            training_family_weight=12.0,
        ),
        inputs={"prepared_arrays":prepare_stage.outputs["prepared_arrays"]},
        outputs=StrictTrainOutputs[OutputDraft](
            model=output(
                path="direct_mil_strict/training/accepted_student.pt",
                loader=load_path,
                data_role="training",
            ),
            resume_state=output(
                path="direct_mil_strict/training/resume_state.pt",
                loader=load_resume_state,
                data_role="training",
            ),
            training_record=output(
                path="direct_mil_strict/training/training.json",
                loader=load_path,
                data_role="training",
            ),
        ),
        metrics=(TUNE_CORRELATION,),
        objective=max(TUNE_CORRELATION),
    )
    infer_stage=stage(
        infer_direct_mil_stage,
        stage_id="infer_strict_direct_mil",
        config=DirectMILInferenceConfig(device="cuda"),
        inputs={
            "prepared_arrays":prepare_stage.outputs["prepared_arrays"],
            "model":train_stage.outputs["model"],
        },
        outputs=StrictInferenceOutputs[OutputDraft](
            predictions=output(
                path="direct_mil_strict/inference/coefficient_predictions.npz",
                loader=load_path,
                data_role="eval",
            ),
            inference_record=output(
                path="direct_mil_strict/inference/inference.json",
                loader=load_path,
                data_role="eval",
            ),
        ),
    )
    eval_stage=stage(
        evaluate_strict_direct_mil,
        stage_id="evaluate_strict_direct_mil",
        config=StrictDirectMILEvaluationConfig(),
        inputs={
            "model":train_stage.outputs["model"],
            "test":sources.benchmark_test,
            "predictions":infer_stage.outputs["predictions"],
            "prepared_arrays":prepare_stage.outputs["prepared_arrays"],
            "response_bundle":sources.response_bundle,
            "ctrl19":sources.ctrl19,
            "global_control_scoring_truth":sources.global_control_scoring_truth,
        },
        outputs=StrictEvaluationOutputs[OutputDraft](
            predictions=output(
                path="direct_mil_strict/evaluation/gene_predictions.npz",
                loader=load_path,
                data_role="benchmark",
            ),
            evaluation_report=output(
                path="direct_mil_strict/evaluation/evaluation.json",
                loader=load_path,
                data_role="benchmark",
            ),
        ),
        metrics=(HOLD_PEARSON_DELTA,),
        objective=max(HOLD_PEARSON_DELTA),
        eval_id="direct_mil_strict_176d_viper",
        split_inputs=("global_control_scoring_truth",),
    )
    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "strict_176d_one_student",
                stages=(prepare_stage,train_stage,infer_stage,eval_stage),
                estimator=train_stage.outputs["model"],
            ),
        ),
        replicates=(replicate(seed=123_460),),
    )
