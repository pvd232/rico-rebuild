"""Declare graph refinement followed by the frozen-policy Hopfield model."""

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
from rico.stages.graph_refine import (
    GraphRefineInferenceConfig,
    GraphRefineTrainConfig,
    build_graph_refined_descriptors,
    train_graph_refiner,
)
from rico.stages.hopfield import (
    construct_hopfield,
    evaluate_hopfield,
    infer_hopfield,
    train_hopfield,
)


@dataclass(frozen=True, slots=True)
class GraphRefineSources:
    cluster64_descriptors: StageInputDraft
    family64: StageInputDraft
    response_targets: StageInputDraft
    response_targets_metadata: StageInputDraft
    gene_catalog: StageInputDraft
    ppi_spectral: StageInputDraft
    joung_tfatlas: StageInputDraft
    scoring_truth: StageInputDraft
    benchmark_test: StageInputDraft


def declare_graph_refine_experiment(
    sources: GraphRefineSources,
    *,
    experiment_id: str = "rico_rotation_free_cuda_v1_graph_refine",
) -> ExperimentDraft:
    """Refine only Family64, then rerun the established Hopfield policy."""
    baseline = CLUSTER64_VARIANTS[
        "cluster64_unrotated_direct_whiten_svd64_fit_only_mps_k1600"
    ]

    graph_training = stage(
        train_graph_refiner,
        stage_id="train_graph_refiner",
        config=GraphRefineTrainConfig(device="cuda"),
        inputs={
            "cluster64_descriptors": sources.cluster64_descriptors,
            "family64": sources.family64,
            "response_targets": sources.response_targets,
            "response_targets_metadata": sources.response_targets_metadata,
            "gene_catalog": sources.gene_catalog,
            "ppi_spectral": sources.ppi_spectral,
            "joung_tfatlas": sources.joung_tfatlas,
        },
        outputs=StageOutputs.model_validate(
            {
                "model": output(
                    path="graph_refine/training/model.pt",
                    loader=load_path,
                    data_role="training",
                ),
                "resume_state": output(
                    path="graph_refine/training/resume_state.pt",
                    loader=load_resume_state,
                    data_role="training",
                ),
                "training_record": output(
                    path="graph_refine/training/training.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        metrics=(TUNE_CORRELATION,),
        objective=max(TUNE_CORRELATION),
    )

    descriptors = stage(
        build_graph_refined_descriptors,
        stage_id="build_graph_refined_descriptors",
        config=GraphRefineInferenceConfig(device="cuda", family_scale=1.4),
        inputs={
            "model": graph_training.outputs["model"],
            "cluster64_descriptors": sources.cluster64_descriptors,
            "family64": sources.family64,
            "gene_catalog": sources.gene_catalog,
            "ppi_spectral": sources.ppi_spectral,
            "joung_tfatlas": sources.joung_tfatlas,
        },
        outputs=StageOutputs.model_validate(
            {
                "cluster64_descriptors": output(
                    path="graph_refine/descriptors/cluster64_graph_refined.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "metadata": output(
                    path="graph_refine/descriptors/metadata.json",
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
    training = stage(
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
            "model": training.outputs["model"],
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
            "model": training.outputs["model"],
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
        eval_id="graph_refine_hopfield",
        split_inputs=("scoring_truth",),
    )

    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "graph_refined_family64",
                stages=(
                    graph_training,
                    descriptors,
                    construction,
                    training,
                    inference,
                    evaluation,
                ),
                estimator=training.outputs["model"],
            ),
        ),
        replicates=(replicate(seed=123_457),),
    )
