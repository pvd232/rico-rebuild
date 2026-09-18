"""Bind the canonical K562 response-block experiment for execution."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.k562.response_blocks import (
    declare_response_block_experiment,
)


def response_block_plan(
    *,
    response_program_bank: StageInputDraft,
    response_program_bank_metadata: StageInputDraft,
    source: GitSource,
    env: EnvSpec,
) -> RunPlanDraft:
    """Bind source and runtime to the canonical response-block reconstruction."""
    return plan(
        experiment=declare_response_block_experiment(
            response_program_bank=response_program_bank,
            response_program_bank_metadata=response_program_bank_metadata,
        ),
        source=source,
        env=env,
    )
