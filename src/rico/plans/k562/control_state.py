"""Bind the canonical K562 control-state experiment for execution."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.k562.control_state import declare_control_state_experiment


def control_state_plan(
    *,
    slim_atlas: StageInputDraft,
    control_program_bank: StageInputDraft,
    control_program_bank_metadata: StageInputDraft,
    response_program_panel: StageInputDraft,
    perturbation_splits: StageInputDraft,
    source: GitSource,
    env: EnvSpec,
) -> RunPlanDraft:
    """Bind source and runtime to ctrl19 projection and transport."""
    return plan(
        experiment=declare_control_state_experiment(
            slim_atlas=slim_atlas,
            control_program_bank=control_program_bank,
            control_program_bank_metadata=control_program_bank_metadata,
            response_program_panel=response_program_panel,
            perturbation_splits=perturbation_splits,
        ),
        source=source,
        env=env,
    )
