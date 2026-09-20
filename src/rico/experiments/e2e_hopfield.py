"""Declare End-to-End Hopfield experiment and modular loss variants."""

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
from viper.metrics import max, min
from viper.outputs import OutputDraft, StageOutputs, output

from rico.artifact_loaders.path_bundle import load as load_bundle
from rico.artifact_loaders.path_file import load as load_path
from rico.artifact_loaders.resume_state import load as load_resume_state
from rico.config import UnrotatedDescriptorConfig
from rico.domain.e2e_hopfield import (
    EndToEndHopfieldConstructionConfig,
    EndToEndHopfieldEvaluationConfig,
    EndToEndHopfieldInferenceConfig,
    EndToEndHopfieldTrainingConfig,
)
from rico.domain.hopfield import HopfieldDiagnosticConfig
from rico.experiments.hopfield import (
    HOLD_PEARSON_DELTA,
    HopfieldDiagnosticConfig,
    HopfieldEvaluationOutputs,
    HopfieldInferenceOutputs,
    HopfieldTrainingOutputs,
)
from rico.losses.metrics import TUNE_CORRELATION_MEASURE
from rico.stages.e2e_hopfield import (
    construct_e2e_hopfield,
    diagnose_e2e_hopfield,
    evaluate_e2e_hopfield,
    infer_e2e_hopfield,
    train_e2e_hopfield,
)
from rico.stages.unrotated import unrotated_descriptors

Artifact = StageInputDraft


@dataclass(frozen=True, slots=True)
class EndToEndHopfieldSources:
    """Inputs bound to End-to-End Hopfield pipeline."""

    core83: Artifact
    family64: Artifact
    response_targets: Artifact
    response_targets_metadata: Artifact
    global_control_scoring_truth: Artifact


E2E_LOSS_VARIANTS: dict[str, Literal["hopfield_dual_kl", "pearson_delta", "cosine", "mse"]] = {
    "variant_dual_kl": "hopfield_dual_kl",
    "variant_pearson_delta": "pearson_delta",
    "variant_cosine": "cosine",
    "variant_mse": "mse",
}


def _build_e2e_variant(
    *,
    variant_id: str,
    loss_id: Literal["hopfield_dual_kl", "pearson_delta", "cosine", "mse"],
    sources: EndToEndHopfieldSources,
    device: Literal["cpu", "cuda"],
) -> VariantDraft:
    """Build stages for one End-to-End Hopfield loss variant."""
    # 1. Build unrotated descriptors
    desc_stage = stage(
        unrotated_descriptors,
        stage_id="build_unrotated_descriptors",
        config=UnrotatedDescriptorConfig(
            dimensions=147,
            method="knn_retrieval",
            retrieval_pool="fit_only",
            knn_k=16,
            knn_temperature=0.20,
            family64_scale=1.3,
        ),
        inputs={
            "core83": sources.core83,
            "family64": sources.family64,
            "response_targets": sources.response_targets,
        },
        outputs=StageOutputs.model_validate(
            {
                "unrotated_descriptors": output(
                    path=f"descriptors/{variant_id}_unrotated_147d.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "unrotated_descriptors_metadata": output(
                    path=f"descriptors/{variant_id}_unrotated_147d.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
    )

    model_inputs = {
        "unrotated_descriptors": desc_stage.outputs["unrotated_descriptors"],
        "response_targets": sources.response_targets,
        "response_targets_metadata": sources.response_targets_metadata,
    }

    # 2. Construct E2E Hopfield
    construction = stage(
        construct_e2e_hopfield,
        stage_id="construct_e2e_hopfield",
        config=EndToEndHopfieldConstructionConfig(),
        inputs=model_inputs,
        outputs=StageOutputs.model_validate(
            {
                "initialized_encoder": output(
                    path="e2e_hopfield/construction/initialized_encoder.pt",
                    loader=load_path,
                    data_role="training",
                ),
                "construction_record": output(
                    path="e2e_hopfield/construction/construction.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
    )

    # 3. Train E2E Hopfield
    training = stage(
        train_e2e_hopfield,
        stage_id="train_e2e_hopfield",
        config=EndToEndHopfieldTrainingConfig(loss_id=loss_id, device=device),
        inputs={
            **model_inputs,
            "initialized_encoder": construction.outputs["initialized_encoder"],
        },
        outputs=StageOutputs.model_validate(
            {
                "model": output(
                    path="e2e_hopfield/training/accepted_model.pt",
                    loader=load_path,
                    data_role="training",
                ),
                "resume_state": output(
                    path="e2e_hopfield/training/resume_state.pt",
                    loader=load_resume_state,
                    data_role="training",
                ),
                "checkpoints": output(
                    path="e2e_hopfield/training/checkpoints",
                    loader=load_bundle,
                    data_role="training",
                    kind="bundle",
                ),
                "training_record": output(
                    path="e2e_hopfield/training/training.json",
                    loader=load_path,
                    data_role="training",
                ),
                "training_log": output(
                    path="e2e_hopfield/training/training.jsonl",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        metrics=(TUNE_CORRELATION_MEASURE,),
        objective=max(TUNE_CORRELATION_MEASURE),
    )

    # 4. Infer E2E Hopfield
    inference = stage(
        infer_e2e_hopfield,
        stage_id="infer_e2e_hopfield",
        config=EndToEndHopfieldInferenceConfig(device=device),
        inputs={
            **model_inputs,
            "model": training.outputs["model"],
        },
        outputs=HopfieldInferenceOutputs[OutputDraft](
            predictions=output(
                path="e2e_hopfield/inference/predictions.npz",
                loader=load_path,
                data_role="eval",
            ),
            attention=output(
                path="e2e_hopfield/inference/attention.json",
                loader=load_path,
                data_role="eval",
            ),
        ),
    )

    # 5. Diagnose E2E Hopfield
    diagnostics = stage(
        diagnose_e2e_hopfield,
        stage_id="diagnose_e2e_hopfield",
        config=HopfieldDiagnosticConfig(),
        inputs={
            **model_inputs,
            "model": training.outputs["model"],
            "predictions": inference.outputs["predictions"],
            "attention": inference.outputs["attention"],
        },
        outputs=StageOutputs[OutputDraft](
            diagnostics=output(
                path="e2e_hopfield/diagnostics/diagnostics.json",
                loader=load_path,
                data_role="eval",
            )
        ),
    )

    # 6. Evaluate E2E Hopfield
    evaluation = stage(
        evaluate_e2e_hopfield,
        stage_id="evaluate_e2e_hopfield",
        config=EndToEndHopfieldEvaluationConfig(),
        inputs={
            "response_targets_metadata": sources.response_targets_metadata,
            "scoring_truth": sources.global_control_scoring_truth,
            "candidate_predictions": inference.outputs["predictions"],
        },
        outputs=HopfieldEvaluationOutputs[OutputDraft](
            predictions=output(
                path="e2e_hopfield/evaluation/candidate_hold_predictions.npz",
                loader=load_path,
                data_role="benchmark",
            ),
            evaluation_report=output(
                path="e2e_hopfield/evaluation/pearson_delta.json",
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


def declare_e2e_hopfield_experiment(
    sources: EndToEndHopfieldSources,
    *,
    device: Literal["cpu", "cuda"] = "cpu",
    experiment_id: str = "k562_e2e_hopfield_loss_variants",
    variant_keys: tuple[str, ...] | None = None,
) -> ExperimentDraft:
    """Declare End-to-End Hopfield experiment across modular loss variants."""
    selected_variants: dict[str, Literal["hopfield_dual_kl", "pearson_delta", "cosine", "mse"]] = (
        E2E_LOSS_VARIANTS
        if variant_keys is None
        else {k: E2E_LOSS_VARIANTS[k] for k in variant_keys if k in E2E_LOSS_VARIANTS}
    )
    variant_drafts = [
        _build_e2e_variant(
            variant_id=vid,
            loss_id=lid,
            sources=sources,
            device=device,
        )
        for vid, lid in selected_variants.items()
    ]
    return experiment(
        experiment_id=experiment_id,
        variants=tuple(variant_drafts),
        replicates=(replicate(seed=123_457),),
    )
