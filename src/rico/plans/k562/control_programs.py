"""Select one concrete execution of the K562 control-program experiment."""

from viper.authoring import RunPlanDraft, plan
from viper.benchmark import RunArtifactDraft
from viper.ids import ReplicateId, VariantId
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.k562.control_programs import (
    declare_control_program_experiment,
)


def control_program_plan(
    *,
    slim_atlas: RunArtifactDraft,
    control_program_panel: RunArtifactDraft,
    variant: VariantId,
    source: GitSource,
    env: EnvSpec,
    replicate: ReplicateId = "seed_0",
) -> RunPlanDraft:
    """Select one control-program variant and replicate for execution."""
    return plan(
        experiment=declare_control_program_experiment(
            slim_atlas=slim_atlas,
            control_program_panel=control_program_panel,
        ),
        variant=variant,
        replicate=replicate,
        source=source,
        env=env,
    )
