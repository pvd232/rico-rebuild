"""Declare graph SVD imputation with frozen Hopfield inference."""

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
from viper.metrics import max, measure
from viper.outputs import OutputDraft, StageOutputs, output

from rico.artifact_loaders.path_bundle import load as load_bundle
from rico.artifact_loaders.path_file import load as load_path
from rico.artifact_loaders.resume_state import load as load_resume_state
from rico.domain.hopfield import (
    HopfieldConstructionConfig,
    HopfieldEvaluationConfig,
)
from rico.experiments.cluster64_hopfield import CLUSTER64_VARIANTS
from rico.experiments.hopfield import (
    HOLD_PEARSON_DELTA,
    TUNE_CORRELATION,
    HopfieldConstructionOutputs,
    HopfieldEvaluationOutputs,
    HopfieldInferenceOutputs,
    HopfieldTrainingOutputs,
)
from rico.stages.graph_svd_impute import (
    GraphSVDImputeBuildConfig,
    GraphSVDImputeTrainConfig,
    build_graph_svd_imputed_descriptors,
    graph_svd_tune_correlation,
    train_graph_svd_imputer,
)
from rico.stages.hopfield import (
    construct_hopfield,
    evaluate_hopfield,
    infer_hopfield,
    train_hopfield,
)


GRAPH_SVD_TUNE = measure(graph_svd_tune_correlation)


@dataclass(frozen=True, slots=True)
class GraphSVDImputeSources:
    cluster64_descriptors: StageInputDraft
    family64: StageInputDraft
    response_targets: StageInputDraft
    response_targets_metadata: StageInputDraft
    gene_catalog: StageInputDraft
    ppi_spectral: StageInputDraft
    joung_tfatlas: StageInputDraft
    scoring_truth: StageInputDraft
    benchmark_test: StageInputDraft


def declare_graph_svd_impute_experiment(
    sources: GraphSVDImputeSources,
    *,
    experiment_id: str = "rico_rotation_free_cuda_v1_graph_svd_impute",
) -> ExperimentDraft:
    baseline = CLUSTER64_VARIANTS[
        "cluster64_unrotated_direct_whiten_svd64_fit_only_mps_k1600"
    ]

    selection = stage(
        train_graph_svd_imputer,
        stage_id="train_graph_svd_imputer",
        config=GraphSVDImputeTrainConfig(device="cuda"),
        inputs={
            "cluster64_descriptors": sources.cluster64_descriptors,
            "family64": sources.family64,
            "gene_catalog": sources.gene_catalog,
            "ppi_spectral": sources.ppi_spectral,
            "joung_tfatlas": sources.joung_tfatlas,
        },
        outputs=StageOutputs.model_validate(
            {
                "model": output(
                    path="graph_svd/selection/model.pt",
                    loader=load_path,
                    data_role="training",
                ),
                "resume_state": output(
                    path="graph_svd/selection/resume_state.pt",
                    loader=load_resume_state,
                    data_role="training",
                ),
                "selection_record": output(
                    path="graph_svd/selection/selection.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        metrics=(GRAPH_SVD_TUNE,),
        objective=max(GRAPH_SVD_TUNE),
    )

    descriptors = stage(
        build_graph_svd_imputed_descriptors,
        stage_id="build_graph_svd_imputed_descriptors",
        config=GraphSVDImputeBuildConfig(device="cuda"),
        inputs={
            "model": selection.outputs["model"],
            "cluster64_descriptors": sources.cluster64_descriptors,
            "family64": sources.family64,
            "gene_catalog": sources.gene_catalog,
            "ppi_spectral": sources.ppi_spectral,
            "joung_tfatlas": sources.joung_tfatlas,
        },
        outputs=StageOutputs.model_validate(
            {
                "cluster64_descriptors": output(
                    path="graph_svd/descriptors/cluster64_graph_svd.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "metadata": output(
                    path="graph_svd/descriptors/metadata.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
    )

    model_inputs = {
        "cluster64_descriptors": descriptors.outputs["cluster64_descriptors"],
        "response_targets": sources.response_targets,
        "response_targets_metadata": sources.response_targets_metadata,
    }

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
    )

    hopfield_training = stage(
        train_hopfield,
        stage_id="train_hopfield",
        config=baseline.train.model_copy(update={"device": "cuda"}),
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
    )

    inference = stage(
        infer_hopfield,
        stage_id="infer_hopfield",
        config=baseline.infer.model_copy(update={"device": "cuda"}),
        inputs={
            **model_inputs,
            "model": hopfield_training.outputs["model"],
        },
        outputs=HopfieldInferenceOutputs[OutputDraft](
            predictions=output(
                path="hopfield/inference/predictions.npz",
                loader=load_path,
                data_role="eval",
            ),
            attention=output(
                path="hopfield/inference/attention.json",
                loader=load_path,
                data_role="eval",
            ),
        ),
    )

    evaluation = stage(
        evaluate_hopfield,
        stage_id="evaluate_hopfield",
        config=HopfieldEvaluationConfig(),
        inputs={
            "model": hopfield_training.outputs["model"],
            "test": sources.benchmark_test,
            "response_targets_metadata": sources.response_targets_metadata,
            "scoring_truth": sources.scoring_truth,
            "candidate_predictions": inference.outputs["predictions"],
        },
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
        eval_id="graph_svd_impute_hopfield",
        split_inputs=("scoring_truth",),
    )

    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "graph_svd_hold_impute",
                stages=(
                    selection,
                    descriptors,
                    construction,
                    hopfield_training,
                    inference,
                    evaluation,
                ),
                estimator=hopfield_training.outputs["model"],
            ),
        ),
        replicates=(replicate(seed=123_457),),
    )
