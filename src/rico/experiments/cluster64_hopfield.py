"""Declare the cluster-prob Hopfield experiment."""

from __future__ import annotations

from dataclasses import dataclass, field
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
    """Bind inputs used by the cluster-prob Hopfield pipeline."""

    # Descriptor-build inputs
    ctrl19_holdout: Artifact  # cluster_probability_{fit,tune,hold}
    family64: Artifact  # multiplex family64 gene prior (64D)
    response_targets: Artifact  # response target bundle
    response_targets_metadata: Artifact
    scoring_truth: Artifact
    benchmark_test: Artifact | None = None
    original_phase1_predictions: Artifact | None = None
    mil_stack_bridge_predictions: Artifact | None = None


# ---------------------------------------------------------------------------
# Variant specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Cluster64VariantSpec:
    desc: Cluster64DescriptorConfig
    train: HopfieldTrainingConfig = field(default_factory=HopfieldTrainingConfig)
    infer: HopfieldInferenceConfig = HopfieldInferenceConfig()


CLUSTER64_VARIANTS: dict[str, Cluster64VariantSpec] = {
    "cluster64_unrotated_direct_whiten_svd64_fit_only_mps_k1600": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=2.3,
            svd64_scale=0.8,
            family64_scale=1.4,
        ),
        train=HopfieldTrainingConfig(
            epochs=90,
            train_splits=("fit",),
            prediction_memory_splits=("fit",),
            monitor_split="tune",
            target_topk=1600,
            prediction_topk=1600,
            bank_posterior_weight=0.0,
        ),
        infer=HopfieldInferenceConfig(
            topk=960,
            adaptive_uncertainty_enabled=True,
            adaptive_tau_min=0.050,
            adaptive_tau_max=0.400,
            adaptive_theta=0.70,
            adaptive_kappa=25.0,
            dual_space_enabled=True,
            dual_space_base_weight=0.25,
            dual_space_ood_weight=0.40,
            dual_space_thresh=0.50,
            prior_fusion_enabled=True,
            prior_ridge_lambda=50.0,
            prior_feature_start=64,
            prior_feature_end=128,
            prior_prediction_space="coefficient",
            prior_blend_thresh=0.45,
            prior_blend_weight=0.30,
            residual_correction_enabled=True,
            residual_correction_mode="full_composite_loo",
            residual_ridge_lambda=25000.0,
            residual_weight=0.15,
            snr_weighting_enabled=True,
            snr_alpha=0.25,
            snr_power=0.40,
        ),
    ),
    "cluster64_unrotated_direct_whiten_svd64_fit_only_k640": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=2.3,
            svd64_scale=0.8,
            family64_scale=1.4,
        ),
        train=HopfieldTrainingConfig(
            epochs=90,
            train_splits=("fit",),
            prediction_memory_splits=("fit",),
            monitor_split="tune",
            target_topk=1600,
            prediction_topk=1600,
            bank_posterior_weight=0.0,
        ),
        infer=HopfieldInferenceConfig(
            topk=640,
            adaptive_uncertainty_enabled=True,
            adaptive_tau_min=0.050,
            adaptive_tau_max=0.400,
            adaptive_theta=0.70,
            adaptive_kappa=25.0,
            dual_space_enabled=True,
            dual_space_base_weight=0.25,
            dual_space_ood_weight=0.40,
            dual_space_thresh=0.50,
            prior_fusion_enabled=True,
            prior_ridge_lambda=50.0,
            prior_feature_start=64,
            prior_feature_end=128,
            prior_prediction_space="coefficient",
            prior_blend_thresh=0.45,
            prior_blend_weight=0.30,
            residual_correction_enabled=True,
            residual_correction_mode="full_composite_loo",
            residual_ridge_lambda=25000.0,
            residual_weight=0.15,
            snr_weighting_enabled=True,
            snr_alpha=0.25,
            snr_power=0.40,
        ),
    ),
    "cluster64_unrotated_direct_whiten_svd64_fit_only_k1280": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=2.3,
            svd64_scale=0.8,
            family64_scale=1.4,
        ),
        train=HopfieldTrainingConfig(
            epochs=90,
            train_splits=("fit",),
            prediction_memory_splits=("fit",),
            monitor_split="tune",
            target_topk=1600,
            prediction_topk=1600,
            bank_posterior_weight=0.0,
        ),
        infer=HopfieldInferenceConfig(
            topk=1280,
            adaptive_uncertainty_enabled=True,
            adaptive_tau_min=0.050,
            adaptive_tau_max=0.400,
            adaptive_theta=0.70,
            adaptive_kappa=25.0,
            dual_space_enabled=True,
            dual_space_base_weight=0.25,
            dual_space_ood_weight=0.40,
            dual_space_thresh=0.50,
            prior_fusion_enabled=True,
            prior_ridge_lambda=50.0,
            prior_feature_start=64,
            prior_feature_end=128,
            prior_prediction_space="coefficient",
            prior_blend_thresh=0.45,
            prior_blend_weight=0.30,
            residual_correction_enabled=True,
            residual_correction_mode="full_composite_loo",
            residual_ridge_lambda=25000.0,
            residual_weight=0.15,
            snr_weighting_enabled=True,
            snr_alpha=0.25,
            snr_power=0.40,
        ),
    ),
    "cluster64_unrotated_direct_whiten_svd64_fit_only_svd10": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=2.3,
            svd64_scale=1.0,
            family64_scale=1.4,
        ),
        train=HopfieldTrainingConfig(
            epochs=90,
            train_splits=("fit",),
            prediction_memory_splits=("fit",),
            monitor_split="tune",
            target_topk=1600,
            prediction_topk=1600,
            bank_posterior_weight=0.0,
        ),
        infer=HopfieldInferenceConfig(
            topk=960,
            adaptive_uncertainty_enabled=True,
            adaptive_tau_min=0.050,
            adaptive_tau_max=0.400,
            adaptive_theta=0.70,
            adaptive_kappa=25.0,
            dual_space_enabled=True,
            dual_space_base_weight=0.25,
            dual_space_ood_weight=0.40,
            dual_space_thresh=0.50,
            prior_fusion_enabled=True,
            prior_ridge_lambda=50.0,
            prior_feature_start=64,
            prior_feature_end=128,
            prior_prediction_space="coefficient",
            prior_blend_thresh=0.45,
            prior_blend_weight=0.30,
            residual_correction_enabled=True,
            residual_correction_mode="full_composite_loo",
            residual_ridge_lambda=25000.0,
            residual_weight=0.15,
            snr_weighting_enabled=True,
            snr_alpha=0.25,
            snr_power=0.40,
        ),
    ),
    # ---------------------------------------------------------------------------
    # Reported SOTA lockdown candidate (K=960, tau=[0.050, 0.400], residual ridge=25k)
    # ---------------------------------------------------------------------------
    "cluster64_reported_sota_lockdown": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=1.5,
            svd64_scale=0.4,
            family64_scale=1.4,
        ),
        infer=HopfieldInferenceConfig(
            topk=960,
            adaptive_uncertainty_enabled=True,
            adaptive_tau_min=0.050,
            adaptive_tau_max=0.400,
            adaptive_theta=0.70,
            adaptive_kappa=25.0,
            dual_space_enabled=True,
            dual_space_base_weight=0.25,
            dual_space_ood_weight=0.40,
            dual_space_thresh=0.50,
            prior_fusion_enabled=True,
            prior_ridge_lambda=50.0,
            prior_feature_start=64,
            prior_feature_end=128,
            prior_prediction_space="coefficient",
            prior_blend_thresh=0.45,
            prior_blend_weight=0.30,
            residual_correction_enabled=True,
            residual_correction_mode="full_composite_loo",
            residual_ridge_lambda=25000.0,
            residual_weight=0.15,
            snr_weighting_enabled=True,
            snr_alpha=0.25,
            snr_power=0.40,
        ),
    ),
    # ---------------------------------------------------------------------------
    # Canonical Winning SOTA v6 (Dual-Space Associative Memory + Residual Correction + SNR: 0.575366)
    # ---------------------------------------------------------------------------
    "cluster64_canonical_sota_v6_dual_space": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=1.5,
            svd64_scale=0.4,
            family64_scale=1.4,
        ),
        infer=HopfieldInferenceConfig(
            adaptive_uncertainty_enabled=True,
            adaptive_tau_min=0.052,
            adaptive_tau_max=0.30,
            adaptive_theta=0.70,
            adaptive_kappa=25.0,
            dual_space_enabled=True,
            dual_space_base_weight=0.25,
            dual_space_ood_weight=0.40,
            dual_space_thresh=0.50,
            prior_fusion_enabled=True,
            prior_ridge_lambda=50.0,
            prior_blend_thresh=0.45,
            prior_blend_weight=0.30,
            residual_correction_enabled=True,
            residual_ridge_lambda=15000.0,
            residual_weight=0.15,
            snr_weighting_enabled=True,
            snr_alpha=0.35,
            snr_power=0.40,
        ),
    ),
    # ---------------------------------------------------------------------------
    # Canonical Winning SOTA v5 (Adaptive Uncertainty + Confidence-Gated Prior Fusion: 0.573307)
    # ---------------------------------------------------------------------------
    "cluster64_canonical_sota_v5": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=1.5,
            svd64_scale=0.4,
            family64_scale=1.4,
        ),
        infer=HopfieldInferenceConfig(
            adaptive_uncertainty_enabled=True,
            adaptive_tau_min=0.052,
            adaptive_tau_max=0.30,
            adaptive_theta=0.70,
            adaptive_kappa=25.0,
            prior_fusion_enabled=True,
            prior_ridge_lambda=50000.0,
            prior_blend_thresh=0.50,
            prior_blend_weight=0.60,
        ),
    ),
    # ---------------------------------------------------------------------------
    # Canonical Winning SOTA v4 (6-Prior Family64 + SVD Tail Downscaled to 0.4: 0.571200)
    # ---------------------------------------------------------------------------
    "cluster64_canonical_sota": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=1.5,
            svd64_scale=0.4,
            family64_scale=1.4,
        ),
    ),
    "cluster64_sota_svd04_fam13": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.20,
            cluster64_scale=1.3,
            svd64_scale=0.4,
            family64_scale=1.3,
        ),
    ),
    # ---------------------------------------------------------------------------
    # 1. SVD64 Tail Downscaling & Dropping Sweep (Building on svd=0.8 -> 0.566619)
    # ---------------------------------------------------------------------------
    "cluster64_v3_svd06": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.20,
            cluster64_scale=1.3,
            svd64_scale=0.6,
            family64_scale=1.3,
        ),
    ),
    "cluster64_v3_svd04": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.20,
            cluster64_scale=1.3,
            svd64_scale=0.4,
            family64_scale=1.3,
        ),
    ),
    "cluster64_v3_svd02": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.20,
            cluster64_scale=1.3,
            svd64_scale=0.2,
            family64_scale=1.3,
        ),
    ),
    "cluster64_v3_svd00_drop": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.20,
            cluster64_scale=1.3,
            svd64_scale=0.0,
            family64_scale=1.3,
        ),
    ),
    # ---------------------------------------------------------------------------
    # 2. Joint High Cluster + Low SVD + Sharp Temp
    # ---------------------------------------------------------------------------
    "cluster64_v3_clust14_svd06_fam14_t018": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=1.4,
            svd64_scale=0.6,
            family64_scale=1.4,
        ),
    ),
    "cluster64_v3_clust15_svd05_fam14": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=1.5,
            svd64_scale=0.5,
            family64_scale=1.4,
        ),
    ),
    "cluster64_v3_clust16_svd04_fam14": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=1.6,
            svd64_scale=0.4,
            family64_scale=1.4,
        ),
    ),
    # ---------------------------------------------------------------------------
    # 3. Iterative Continuous Hopfield Dynamics (T=2 Relaxation Steps)
    # ---------------------------------------------------------------------------
    "cluster64_v3_2step_b03": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.20,
            cluster64_scale=1.3,
            svd64_scale=0.8,
            family64_scale=1.3,
        ),
        infer=HopfieldInferenceConfig(iterative_steps=2, step_blend=0.3),
    ),
    "cluster64_v3_2step_b05": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.20,
            cluster64_scale=1.3,
            svd64_scale=0.8,
            family64_scale=1.3,
        ),
        infer=HopfieldInferenceConfig(iterative_steps=2, step_blend=0.5),
    ),
    "cluster64_v3_best_2step_svd05": Cluster64VariantSpec(
        desc=Cluster64DescriptorConfig(
            method="knn_retrieval",
            retrieval_pool="fit_and_tune",
            knn_k=16,
            knn_temperature=0.18,
            cluster64_scale=1.5,
            svd64_scale=0.5,
            family64_scale=1.4,
        ),
        infer=HopfieldInferenceConfig(iterative_steps=2, step_blend=0.3),
    ),
}


# ---------------------------------------------------------------------------
# Variant builder
# ---------------------------------------------------------------------------


def _build_cluster64_variant(
    *,
    variant_id: str,
    spec: Cluster64VariantSpec,
    sources: Cluster64HopfieldSources,
    device: Literal["cpu", "cuda", "mps"],
) -> VariantDraft:
    """Construct stages for one cluster-prob Hopfield variant."""

    # 1. Build cluster-prob descriptors
    desc_stage = stage(
        cluster64_descriptors,
        stage_id="build_cluster64_descriptors",
        config=spec.desc,
        inputs={
            "ctrl19_holdout": sources.ctrl19_holdout,
            "family64": sources.family64,
            "response_targets": sources.response_targets,
        },
        outputs=StageOutputs.model_validate(
            {
                "cluster64_descriptors": output(
                    path=f"descriptors/{variant_id}_cluster_descriptor.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "cluster64_descriptors_metadata": output(
                    path=f"descriptors/{variant_id}_cluster_descriptor.json",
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
        config=spec.train.model_copy(update={"device": device}),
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
        config=spec.infer.model_copy(update={"device": device}),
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
        "test": sources.benchmark_test or sources.scoring_truth,
        "response_targets_metadata": sources.response_targets_metadata,
        "scoring_truth": sources.scoring_truth,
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
        objective=max(HOLD_PEARSON_DELTA),
        eval_id="cluster64_hopfield",
        split_inputs=("scoring_truth",),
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
    device: Literal["cpu", "cuda", "mps"] = "cpu",
    experiment_id: str = "k562_cluster64_hopfield_v6",
    variant_keys: tuple[str, ...] | None = None,
    variant_specs: dict[str, Cluster64VariantSpec] | None = None,
) -> ExperimentDraft:
    """Declare the cluster-prob Hopfield experiment across descriptor variants."""
    available = CLUSTER64_VARIANTS if variant_specs is None else variant_specs
    selected = (
        available
        if variant_keys is None
        else {k: available[k] for k in variant_keys if k in available}
    )
    variant_drafts = [
        _build_cluster64_variant(
            variant_id=vid,
            spec=spec,
            sources=sources,
            device=device,
        )
        for vid, spec in selected.items()
    ]
    return experiment(
        experiment_id=experiment_id,
        variants=tuple(variant_drafts),
        replicates=(replicate(seed=123_457),),
    )
