"""Declare the preliminary and hold-enriched K562 response targets."""

from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)
from viper.outputs import StageOutputs, output

from rico.artifact_loaders.path_file import load as load_path
from rico.config import ResponseTargetBundleConfig
from rico.stages.response_targets import (
    CoefficientTargetsFromResponseBundleConfig,
    ResponseTargetBaseFromBundleConfig,
    coefficient_targets_from_response_bundle,
    response_target_base,
    response_target_base_from_bundle,
    response_target_bundle,
)


def response_target_base_stage(
    *,
    slim_atlas: StageInputDraft,
    control_program_panel: StageInputDraft,
    response_program_panel: StageInputDraft,
    control_program_bank: StageInputDraft,
    control_program_bank_metadata: StageInputDraft,
    control_state: StageInputDraft,
    control_state_metadata: StageInputDraft,
    matched_control_residuals: StageInputDraft,
    matched_control_residuals_metadata: StageInputDraft,
    response_program_bank: StageInputDraft,
    response_program_bank_metadata: StageInputDraft,
    response_coordinates: StageInputDraft,
    response_coordinates_metadata: StageInputDraft,
    response_block_definitions: StageInputDraft,
    response_block_definitions_metadata: StageInputDraft,
    perturbation_splits: StageInputDraft,
    config: ResponseTargetBundleConfig | None = None,
) -> StageDraft:
    """Build fit/tune targets and isolated global-control scoring truth."""
    return stage(
        response_target_base,
        stage_id="build_response_target_base",
        config=ResponseTargetBundleConfig() if config is None else config,
        inputs={
            "slim_atlas": slim_atlas,
            "control_program_panel": control_program_panel,
            "response_program_panel": response_program_panel,
            "control_program_bank": control_program_bank,
            "control_program_bank_metadata": control_program_bank_metadata,
            "control_state": control_state,
            "control_state_metadata": control_state_metadata,
            "matched_control_residuals": matched_control_residuals,
            "matched_control_residuals_metadata": matched_control_residuals_metadata,
            "response_program_bank": response_program_bank,
            "response_program_bank_metadata": response_program_bank_metadata,
            "response_coordinates": response_coordinates,
            "response_coordinates_metadata": response_coordinates_metadata,
            "response_block_definitions": response_block_definitions,
            "response_block_definitions_metadata": response_block_definitions_metadata,
            "perturbation_splits": perturbation_splits,
        },
        outputs=StageOutputs.model_validate(
            {
                "response_target_base": output(
                    path="responses/response_target_base.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "global_control_scoring_truth": output(
                    path="responses/global_control_scoring_truth.npz",
                    loader=load_path,
                    data_role="benchmark",
                ),
                "response_target_base_metadata": output(
                    path="responses/response_target_base.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
        input_roots="download",
    )


def response_target_bundle_stage(
    *,
    response_target_base: StageInputDraft,
    response_target_base_metadata: StageInputDraft,
    ctrl19_holdout: StageInputDraft,
    ctrl19_holdout_metadata: StageInputDraft,
    config: ResponseTargetBundleConfig | None = None,
) -> StageDraft:
    """Add a hold shift predicted from S6 ctrl19 without hold responses."""
    return stage(
        response_target_bundle,
        stage_id="build_response_target_bundle",
        config=ResponseTargetBundleConfig() if config is None else config,
        inputs={
            "response_target_base": response_target_base,
            "response_target_base_metadata": response_target_base_metadata,
            "ctrl19_holdout": ctrl19_holdout,
            "ctrl19_holdout_metadata": ctrl19_holdout_metadata,
        },
        outputs=StageOutputs.model_validate(
            {
                "response_target_bundle": output(
                    path="responses/response_target_bundle.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "response_target_bundle_metadata": output(
                    path="responses/response_target_bundle.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
    )


def coefficient_targets_from_response_bundle_stage(
    *,
    response_target_bundle: StageInputDraft,
) -> StageDraft:
    """Extract fit/tune coefficient targets without exposing hold response arrays."""
    return stage(
        coefficient_targets_from_response_bundle,
        stage_id="extract_coefficient_targets",
        config=CoefficientTargetsFromResponseBundleConfig(),
        inputs={"response_target_bundle": response_target_bundle},
        outputs=StageOutputs.model_validate(
            {
                "coefficient_targets": output(
                    path="responses/coefficient_targets.npz",
                    loader=load_path,
                    data_role="training",
                )
            }
        ),
    )


def declare_coefficient_targets_from_response_bundle_experiment(
    *,
    response_target_bundle: StageInputDraft,
) -> ExperimentDraft:
    """Declare coefficient-target extraction from one response target bundle."""
    target = coefficient_targets_from_response_bundle_stage(
        response_target_bundle=response_target_bundle
    )
    return experiment(
        experiment_id="k562_response_coefficient_targets",
        variants=(
            variant(
                "canonical",
                stages=(target,),
                estimator=target.outputs["coefficient_targets"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def response_target_base_from_bundle_stage(
    *,
    response_target_bundle: StageInputDraft,
    response_target_bundle_metadata: StageInputDraft,
) -> StageDraft:
    """Extract the no-hold response-target base from an unrotated bundle."""
    return stage(
        response_target_base_from_bundle,
        stage_id="extract_response_target_base",
        config=ResponseTargetBaseFromBundleConfig(),
        inputs={
            "response_target_bundle": response_target_bundle,
            "response_target_bundle_metadata": response_target_bundle_metadata,
        },
        outputs=StageOutputs.model_validate(
            {
                "response_target_base": output(
                    path="responses/response_target_base.npz",
                    loader=load_path,
                    data_role="training",
                ),
                "response_target_base_metadata": output(
                    path="responses/response_target_base.json",
                    loader=load_path,
                    data_role="training",
                ),
            }
        ),
    )


def declare_response_target_base_from_bundle_experiment(
    *,
    response_target_bundle: StageInputDraft,
    response_target_bundle_metadata: StageInputDraft,
) -> ExperimentDraft:
    """Declare no-hold base extraction from one unrotated response target bundle."""
    target = response_target_base_from_bundle_stage(
        response_target_bundle=response_target_bundle,
        response_target_bundle_metadata=response_target_bundle_metadata,
    )
    return experiment(
        experiment_id="k562_response_target_base_from_bundle",
        variants=(
            variant(
                "canonical",
                stages=(target,),
                estimator=target.outputs["response_target_base"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_response_target_base_experiment(
    *,
    slim_atlas: StageInputDraft,
    control_program_panel: StageInputDraft,
    response_program_panel: StageInputDraft,
    control_program_bank: StageInputDraft,
    control_program_bank_metadata: StageInputDraft,
    control_state: StageInputDraft,
    control_state_metadata: StageInputDraft,
    matched_control_residuals: StageInputDraft,
    matched_control_residuals_metadata: StageInputDraft,
    response_program_bank: StageInputDraft,
    response_program_bank_metadata: StageInputDraft,
    response_coordinates: StageInputDraft,
    response_coordinates_metadata: StageInputDraft,
    response_block_definitions: StageInputDraft,
    response_block_definitions_metadata: StageInputDraft,
    perturbation_splits: StageInputDraft,
    config: ResponseTargetBundleConfig | None = None,
) -> ExperimentDraft:
    """Declare the no-hold response-target base build."""
    target = response_target_base_stage(
        slim_atlas=slim_atlas,
        control_program_panel=control_program_panel,
        response_program_panel=response_program_panel,
        control_program_bank=control_program_bank,
        control_program_bank_metadata=control_program_bank_metadata,
        control_state=control_state,
        control_state_metadata=control_state_metadata,
        matched_control_residuals=matched_control_residuals,
        matched_control_residuals_metadata=matched_control_residuals_metadata,
        response_program_bank=response_program_bank,
        response_program_bank_metadata=response_program_bank_metadata,
        response_coordinates=response_coordinates,
        response_coordinates_metadata=response_coordinates_metadata,
        response_block_definitions=response_block_definitions,
        response_block_definitions_metadata=response_block_definitions_metadata,
        perturbation_splits=perturbation_splits,
        config=config,
    )
    return experiment(
        experiment_id="k562_response_target_base",
        variants=(
            variant(
                "canonical",
                stages=(target,),
                estimator=target.outputs["response_target_base"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )


def declare_response_target_bundle_experiment(
    *,
    response_target_base: StageInputDraft,
    response_target_base_metadata: StageInputDraft,
    ctrl19_holdout: StageInputDraft,
    ctrl19_holdout_metadata: StageInputDraft,
    experiment_id: str = "k562_response_target_bundle_dynamic_control_state",
    config: ResponseTargetBundleConfig | None = None,
) -> ExperimentDraft:
    """Declare final response-target enrichment after S6 ctrl19 exists."""
    target = response_target_bundle_stage(
        response_target_base=response_target_base,
        response_target_base_metadata=response_target_base_metadata,
        ctrl19_holdout=ctrl19_holdout,
        ctrl19_holdout_metadata=ctrl19_holdout_metadata,
        config=config,
    )
    return experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "canonical",
                stages=(target,),
                estimator=target.outputs["response_target_bundle"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
