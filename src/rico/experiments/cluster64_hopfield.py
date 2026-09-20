"""Declare the 192D cluster-prob Hopfield experiment (64D cluster + 64D SVD + 64D family)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from viper.authoring import (
    ExperimentDraft,
    StageInputDraft,
    VariantDraft,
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
from rico.config import Cluster64DescriptorConfig
from rico.domain.hopfield import (
    HopfieldConstructionConfig,
    HopfieldDiagnosticConfig,
    HopfieldEvaluationConfig,
    HopfieldInferenceConfig,
    HopfieldTrainingConfig,
)
from rico.experiments.hopfield import (
    HOLD_PEARSON_DELTA,
    TUNE_CORRELATION,
    HopfieldConstructionOutputs,
    HopfieldEvaluationOutputs,
    HopfieldInferenceOutputs,
    HopfieldTrainingOutputs,
)
from rico.stages.hopfield import (
    construct_hopfield,
    diagnose_hopfield,
    evaluate_hopfield,
    infer_hopfield,
    train_hopfield,
)
from rico.stages.unrotated import cluster64_descriptors

Artifact = StageInputDraft


@dataclass(frozen=True, slots=True)
class Cluster64HopfieldSources:
    """Bind inputs used by the 192D cluster-prob Hopfield pipeline."""

    # Descriptor-build inputs
    ctrl19_holdout: Artifact          # cluster_probability_{fit,tune,hold} (64D)
    family64: Artifact                # multiplex family64 gene prior (64D)
    response_targets: Artifact        # response target bundle
    response_targets_metadata: Artifact
    global_control_scoring_truth: Artifact
    original_phase1_predictions: Artifact | None = None
    mil_stack_bridge_predictions: Artifact | None = None


# ---------------------------------------------------------------------------
# Variant specifications
# ---------------------------------------------------------------------------

CLUSTER64_VARIANTS: dict[str, Cluster64DescriptorConfig] = {
    # Mirror of the SOTA 147D variant (k=16, t=0.20, fit_only, scale=1.3)
    "cluster64_knn_k16_t020": Cluster64DescriptorConfig(
        method="knn_retrieval",
        retrieval_pool="fit_only",
        knn_k=16,
        knn_temperature=0.20,
        family64_scale=1.3,
    ),
    # SOTA neighbourhood size from 147D experiments
    "cluster64_knn_k8_t015": Cluster64DescriptorConfig(
        method="knn_retrieval",
        retrieval_pool="fit_only",
        knn_k=8,
        knn_temperature=0.15,
        family64_scale=1.3,
    ),
    "cluster64_knn_k12_t020": Cluster64DescriptorConfig(
        method="knn_retrieval",
        retrieval_pool="fit_only",
        knn_k=12,
        knn_temperature=0.20,
        family64_scale=1.3,
    ),
    # Try fit+tune retrieval pool
    "cluster64_knn_k16_t020_full_pool": Cluster64DescriptorConfig(
        method="knn_retrieval",
        retrieval_pool="fit_and_tune",
        knn_k=16,
        knn_temperature=0.20,
        family64_scale=1.3,
    ),
    # Higher family scale
    "cluster64_knn_k16_t020_s15": Cluster64DescriptorConfig(
        method="knn_retrieval",
        retrieval_pool="fit_only",
        knn_k=16,
        knn_temperature=0.20,
        family64_scale=1.5,
    ),
}


# ---------------------------------------------------------------------------
# Variant builder
# ---------------------------------------------------------------------------

def _build_cluster64_variant(
    *,
    variant_id: str,
    desc_config: Cluster64DescriptorConfig,
    sources: Cluster64HopfieldSources,
    device: Literal["cpu", "cuda"],
) -> VariantDraft:
    """Construct stages for one 192D cluster-prob Hopfield variant."""

    # 1. Build 192D cluster-prob descriptors
    desc_stage = stage(
        cluster64_descriptors,
        stage_id="build_cluster64_descriptors",
        config=desc_config,
        inputs={
            "ctrl19_holdout": sources.ctrl19_holdout,
            "family64": sources.family64,
            "response_targets": sources.response_targets,
        },
        outputs=StageOutputs.model_validate(
            {
                "cluster64_descriptors": output(
                    path=f"descriptors/{variant_id}_cluster64_192d.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "cluster64_descriptors_metadata": output(
                    path=f"descriptors/{variant_id}_cluster64_192d.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
    )

    model_inputs = {
        "unrotated_descriptors": desc_stage.outputs["cluster64_descriptors"],
        "response_targets": sources.response_targets,
        "response_targets_metadata": sources.response_targets_metadata,
    }

    # 2. Construct Hopfield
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

    # 3. Train Hopfield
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
    )

    # 4. Infer Hopfield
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
                data_role="eval",
            ),
            attention=output(
                path="hopfield/inference/attention.json",
                loader=load_path,
                data_role="eval",
            ),
        ),
    )

    # 5. Diagnose Hopfield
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
                data_role="eval",
            )
        ),
    )

    # 6. Evaluate Hopfield
    evaluation_inputs: dict = {
        "model": training.outputs["model"],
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
        config=HopfieldEvaluationConfig(),
        inputs=evaluation_inputs,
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
    )

    return variant(
        variant_id,
        stages=(
            desc_stage,
            construction,
            training,
            inference,
            diagnostics,
            evaluation,
        ),
        estimator=training.outputs["model"],
    )


# ---------------------------------------------------------------------------
# Experiment declaration
# ---------------------------------------------------------------------------

def declare_cluster64_hopfield_experiment(
    sources: Cluster64HopfieldSources,
    *,
    device: Literal["cpu", "cuda"] = "cpu",
    experiment_id: str = "k562_cluster64_hopfield",
    variant_keys: tuple[str, ...] | None = None,
) -> ExperimentDraft:
    """Declare the 192D cluster-prob Hopfield experiment across descriptor variants."""
    selected = (
        CLUSTER64_VARIANTS
        if variant_keys is None
        else {k: CLUSTER64_VARIANTS[k] for k in variant_keys if k in CLUSTER64_VARIANTS}
    )
    variant_drafts = [
        _build_cluster64_variant(
            variant_id=vid,
            desc_config=cfg,
            sources=sources,
            device=device,
        )
        for vid, cfg in selected.items()
    ]
    return experiment(
        experiment_id=experiment_id,
        variants=tuple(variant_drafts),
        replicates=(replicate(seed=123_457),),
    )
