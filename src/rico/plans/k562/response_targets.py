"""Bind the preliminary and hold-enriched response-target builds."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.k562.response_targets import (
    declare_response_target_base_experiment,
    declare_response_target_bundle_experiment,
)


def response_target_base_plan(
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
    source: GitSource,
    env: EnvSpec,
) -> RunPlanDraft:
    """Bind source and runtime to the no-hold response-target base."""
    return plan(
        experiment=declare_response_target_base_experiment(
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
        ),
        source=source,
        env=env,
    )


def response_target_bundle_plan(
    *,
    response_target_base: StageInputDraft,
    response_target_base_metadata: StageInputDraft,
    ctrl19_holdout: StageInputDraft,
    ctrl19_holdout_metadata: StageInputDraft,
    source: GitSource,
    env: EnvSpec,
) -> RunPlanDraft:
    """Bind source and runtime to final hold-shift enrichment."""
    return plan(
        experiment=declare_response_target_bundle_experiment(
            response_target_base=response_target_base,
            response_target_base_metadata=response_target_base_metadata,
            ctrl19_holdout=ctrl19_holdout,
            ctrl19_holdout_metadata=ctrl19_holdout_metadata,
        ),
        source=source,
        env=env,
    )
