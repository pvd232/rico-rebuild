"""Bind the canonical K562 control-program experiment for execution."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.k562.control_programs import (
    declare_control_program_experiment,
)


def control_program_plan(
    *,
    slim_atlas: StageInputDraft,
    control_program_panel: StageInputDraft,
    source: GitSource,
    env: EnvSpec,
) -> RunPlanDraft:
    """Bind source and runtime to the canonical residualization and cNMF graph."""
    return plan(
        experiment=declare_control_program_experiment(
            slim_atlas=slim_atlas,
            control_program_panel=control_program_panel,
        ),
        source=source,
        env=env,
    )
