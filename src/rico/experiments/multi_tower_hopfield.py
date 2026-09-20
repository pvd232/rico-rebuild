"""Declare Modular Multi-Tower Prior Hopfield experiment and fusion variants."""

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
from rico.domain.hopfield import HopfieldDiagnosticConfig
from rico.domain.multi_tower_hopfield import (
    MultiTowerHopfieldConstructionConfig,
    MultiTowerHopfieldEvaluationConfig,
    MultiTowerHopfieldInferenceConfig,
    MultiTowerHopfieldTrainingConfig,
)
from rico.experiments.hopfield import (
    HOLD_PEARSON_DELTA,
    HopfieldEvaluationOutputs,
    HopfieldInferenceOutputs,
)
from rico.loss.metrics import TUNE_CORRELATION_MEASURE
from rico.stages.multi_tower_hopfield import (
    construct_multi_tower_hopfield,
    diagnose_multi_tower_hopfield,
    evaluate_multi_tower_hopfield,
    infer_multi_tower_hopfield,
    train_multi_tower_hopfield,
)

Artifact = StageInputDraft


@dataclass(frozen=True, slots=True)
class MultiTowerHopfieldSources:
    """Inputs bound to Multi-Tower Hopfield pipeline."""

    gene_catalog: Artifact
    core83: Artifact
    gene_family: Artifact
    protein_domains: Artifact
    subcellular: Artifact
    corum: Artifact
    pathway_hallmark: Artifact
    ppi_spectral: Artifact
    joung_tfatlas: Artifact
    response_targets: Artifact
    response_targets_metadata: Artifact
    global_control_scoring_truth: Artifact
    ctrl19_holdout: Artifact | None = None


@dataclass(frozen=True, slots=True)
class MultiTowerVariantSpec:
    fusion_mode: Literal["hierarchical", "joint", "flat"] = "hierarchical"
    similarity_temperature: float = 0.041
    target_temperature: float = 0.043
    target_topk: int = 1920
    bank_posterior_weight: float = 0.8
    bank_posterior_topk: int = 1280
    bank_posterior_temperature: float = 0.03
    bank_rank: int = 160
    learning_rate: float = 0.0002
    inference_topk: int = 100
    inference_temperature: float = 0.025


MULTI_TOWER_VARIANTS: dict[str, MultiTowerVariantSpec] = {
    "variant_hierarchical_fusion": MultiTowerVariantSpec(fusion_mode="hierarchical"),
    "variant_joint_fusion": MultiTowerVariantSpec(fusion_mode="joint"),
    "variant_flat_uncompressed": MultiTowerVariantSpec(fusion_mode="flat"),
    "variant_sweep_temp_sharp": MultiTowerVariantSpec(
        fusion_mode="hierarchical",
        similarity_temperature=0.025,
        target_temperature=0.025,
        inference_temperature=0.015,
        inference_topk=80,
    ),
    "variant_sweep_temp_smooth": MultiTowerVariantSpec(
        fusion_mode="hierarchical",
        similarity_temperature=0.055,
        target_temperature=0.055,
        inference_temperature=0.035,
        inference_topk=120,
    ),
    "variant_sweep_topk_1280": MultiTowerVariantSpec(
        fusion_mode="hierarchical",
        target_topk=1280,
        bank_posterior_topk=960,
    ),
    "variant_sweep_high_lr": MultiTowerVariantSpec(
        fusion_mode="hierarchical",
        learning_rate=0.0005,
    ),
    "variant_sweep_dense_bank": MultiTowerVariantSpec(
        fusion_mode="hierarchical",
        bank_posterior_weight=1.2,
        bank_rank=200,
    ),
}


def _build_multi_tower_variant(
    *,
    variant_id: str,
    spec: MultiTowerVariantSpec,
    sources: MultiTowerHopfieldSources,
    device: Literal["cpu", "cuda"],
) -> VariantDraft:
    """Build stages for one Multi-Tower Hopfield fusion variant."""
    model_inputs = {
        "gene_catalog": sources.gene_catalog,
        "core83": sources.core83,
        "gene_family": sources.gene_family,
        "protein_domains": sources.protein_domains,
        "subcellular": sources.subcellular,
        "corum": sources.corum,
        "pathway_hallmark": sources.pathway_hallmark,
        "ppi_spectral": sources.ppi_spectral,
        "joung_tfatlas": sources.joung_tfatlas,
        "response_targets": sources.response_targets,
        "response_targets_metadata": sources.response_targets_metadata,
        **({"ctrl19_holdout": sources.ctrl19_holdout} if sources.ctrl19_holdout is not None else {}),
    }

    # 1. Construct Multi-Tower Hopfield
    construction = stage(
        construct_multi_tower_hopfield,
        stage_id="construct_multi_tower_hopfield",
        config=MultiTowerHopfieldConstructionConfig(fusion_mode=spec.fusion_mode),
        inputs=model_inputs,
        outputs=StageOutputs.model_validate(
            {
                "initialized_encoder": output(
                    path=f"multi_tower_hopfield/{variant_id}/construction/initialized_encoder.pt",
                    loader=load_path,
                    data_role="training",
                ),
                "construction_record": output(
                    path=f"multi_tower_hopfield/{variant_id}/construction/construction.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
    )

    # 2. Train Multi-Tower Hopfield
    training = stage(
        train_multi_tower_hopfield,
        stage_id="train_multi_tower_hopfield",
        config=MultiTowerHopfieldTrainingConfig(
            fusion_mode=spec.fusion_mode,
            similarity_temperature=spec.similarity_temperature,
            target_temperature=spec.target_temperature,
            target_topk=spec.target_topk,
            bank_posterior_weight=spec.bank_posterior_weight,
            bank_posterior_topk=spec.bank_posterior_topk,
            bank_posterior_temperature=spec.bank_posterior_temperature,
            bank_rank=spec.bank_rank,
            learning_rate=spec.learning_rate,
            device=device,
        ),
        inputs={
            **model_inputs,
            "initialized_encoder": construction.outputs["initialized_encoder"],
        },
        outputs=StageOutputs.model_validate(
            {
                "model": output(
                    path=f"multi_tower_hopfield/{variant_id}/training/accepted_model.pt",
                    loader=load_path,
                    data_role="training",
                ),
                "resume_state": output(
                    path=f"multi_tower_hopfield/{variant_id}/training/resume_state.pt",
                    loader=load_resume_state,
                    data_role="training",
                ),
                "checkpoints": output(
                    path=f"multi_tower_hopfield/{variant_id}/training/checkpoints",
                    loader=load_bundle,
                    data_role="training",
                    kind="bundle",
                ),
                "training_record": output(
                    path=f"multi_tower_hopfield/{variant_id}/training/training.json",
                    loader=load_path,
                    data_role="training",
                ),
                "training_log": output(
                    path=f"multi_tower_hopfield/{variant_id}/training/training.jsonl",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        metrics=(TUNE_CORRELATION_MEASURE,),
        objective=max(TUNE_CORRELATION_MEASURE),
    )

    # 3. Infer Multi-Tower Hopfield
    inference = stage(
        infer_multi_tower_hopfield,
        stage_id="infer_multi_tower_hopfield",
        config=MultiTowerHopfieldInferenceConfig(
            topk=spec.inference_topk,
            temperature=spec.inference_temperature,
            device=device,
        ),
        inputs={
            **model_inputs,
            "model": training.outputs["model"],
        },
        outputs=HopfieldInferenceOutputs[OutputDraft](
            predictions=output(
                path=f"multi_tower_hopfield/{variant_id}/inference/predictions.npz",
                loader=load_path,
                data_role="eval",
            ),
            attention=output(
                path=f"multi_tower_hopfield/{variant_id}/inference/attention.json",
                loader=load_path,
                data_role="eval",
            ),
        ),
    )

    # 4. Diagnose Multi-Tower Hopfield
    diagnostics = stage(
        diagnose_multi_tower_hopfield,
        stage_id="diagnose_multi_tower_hopfield",
        config=HopfieldDiagnosticConfig(),
        inputs={
            **model_inputs,
            "model": training.outputs["model"],
            "predictions": inference.outputs["predictions"],
            "attention": inference.outputs["attention"],
        },
        outputs=StageOutputs[OutputDraft](
            diagnostics=output(
                path=f"multi_tower_hopfield/{variant_id}/diagnostics/diagnostics.json",
                loader=load_path,
                data_role="eval",
            )
        ),
    )

    # 5. Evaluate Multi-Tower Hopfield
    evaluation = stage(
        evaluate_multi_tower_hopfield,
        stage_id="evaluate_multi_tower_hopfield",
        config=MultiTowerHopfieldEvaluationConfig(),
        inputs={
            "response_targets_metadata": sources.response_targets_metadata,
            "scoring_truth": sources.global_control_scoring_truth,
            "candidate_predictions": inference.outputs["predictions"],
        },
        outputs=HopfieldEvaluationOutputs[OutputDraft](
            predictions=output(
                path=f"multi_tower_hopfield/{variant_id}/evaluation/candidate_hold_predictions.npz",
                loader=load_path,
                data_role="benchmark",
            ),
            evaluation_report=output(
                path=f"multi_tower_hopfield/{variant_id}/evaluation/pearson_delta.json",
                loader=load_path,
                data_role="benchmark",
            ),
        ),
        metrics=(HOLD_PEARSON_DELTA,),
    )

    return variant(
        variant_id,
        stages=(
            construction,
            training,
            inference,
            diagnostics,
            evaluation,
        ),
        estimator=training.outputs["model"],
    )


def declare_multi_tower_hopfield_experiment(
    sources: MultiTowerHopfieldSources,
    *,
    device: Literal["cpu", "cuda"] = "cpu",
    experiment_id: str = "k562_multi_tower_hopfield",
    variant_keys: tuple[str, ...] | None = None,
) -> ExperimentDraft:
    """Declare Modular Multi-Tower Prior Hopfield experiment across fusion strategies and sweeps."""
    selected_variants: dict[str, MultiTowerVariantSpec] = (
        MULTI_TOWER_VARIANTS
        if variant_keys is None
        else {k: MULTI_TOWER_VARIANTS[k] for k in variant_keys if k in MULTI_TOWER_VARIANTS}
    )
    variant_drafts = [
        _build_multi_tower_variant(
            variant_id=vid,
            spec=spec,
            sources=sources,
            device=device,
        )
        for vid, spec in selected_variants.items()
    ]
    return experiment(
        experiment_id=experiment_id,
        variants=tuple(variant_drafts),
        replicates=(replicate(seed=123_457),),
    )

