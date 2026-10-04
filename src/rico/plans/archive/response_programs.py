"""Select one executable K562 response-program experiment variant."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.ids import ReplicateId, VariantId
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.config import ResponseProgramBankConfig
from rico.experiments.response_programs import (
    declare_response_program_experiment,
)


def response_program_plan(
    *,
    matched_control_residuals: StageInputDraft,
    matched_control_residuals_metadata: StageInputDraft,
    response_program_panel: StageInputDraft,
    variant: VariantId,
    source: GitSource,
    env: EnvSpec,
    replicate: ReplicateId = "seed_0",
    config: ResponseProgramBankConfig | None = None,
) -> RunPlanDraft:
    """Bind source, runtime, inputs, variant, and replicate into one run plan."""

    return plan(
        experiment=declare_response_program_experiment(
            matched_control_residuals=matched_control_residuals,
            matched_control_residuals_metadata=(matched_control_residuals_metadata),
            response_program_panel=response_program_panel,
            config=config,
        ),
        variant=variant,
        replicate=replicate,
        source=source,
        env=env,
    )
