"""Bind the canonical K562 response-coordinate experiment for execution."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.k562.response_coordinates import (
    declare_response_coordinate_experiment,
)


def response_coordinate_plan(
    *,
    matched_control_residuals: StageInputDraft,
    matched_control_residual_cells: StageInputDraft,
    matched_control_residuals_metadata: StageInputDraft,
    response_program_bank: StageInputDraft,
    response_program_bank_metadata: StageInputDraft,
    source: GitSource,
    env: EnvSpec,
) -> RunPlanDraft:
    """Bind source and runtime to the canonical response-coordinate fit."""
    return plan(
        experiment=declare_response_coordinate_experiment(
            matched_control_residuals=matched_control_residuals,
            matched_control_residual_cells=matched_control_residual_cells,
            matched_control_residuals_metadata=matched_control_residuals_metadata,
            response_program_bank=response_program_bank,
            response_program_bank_metadata=response_program_bank_metadata,
        ),
        source=source,
        env=env,
    )
