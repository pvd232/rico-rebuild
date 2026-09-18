"""Bind the complete K562 response-reconstruction graph for execution."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.k562.response_reconstruction import (
    declare_response_reconstruction_experiment,
)


def response_reconstruction_plan(
    *,
    slim_atlas: StageInputDraft,
    control_program_panel: StageInputDraft,
    response_program_panel: StageInputDraft,
    perturbation_splits: StageInputDraft,
    control_program_bank: StageInputDraft | None = None,
    control_program_bank_metadata: StageInputDraft | None = None,
    source: GitSource,
    env: EnvSpec,
) -> RunPlanDraft:
    """Bind source and runtime to the complete response-reconstruction graph."""
    return plan(
        experiment=declare_response_reconstruction_experiment(
            slim_atlas=slim_atlas,
            control_program_panel=control_program_panel,
            response_program_panel=response_program_panel,
            perturbation_splits=perturbation_splits,
            control_program_bank=control_program_bank,
            control_program_bank_metadata=control_program_bank_metadata,
        ),
        source=source,
        env=env,
    )
