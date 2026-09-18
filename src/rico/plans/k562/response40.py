"""Compile one executable response40 plan."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.k562.response40 import declare_response40_experiment


def response40_plan(
    *,
    response_target_base: StageInputDraft,
    response_block_definitions: StageInputDraft,
    family64: StageInputDraft,
    source: GitSource,
    env: EnvSpec,
) -> RunPlanDraft:
    """Bind accepted source-derived artifacts to the historical response40 build."""
    return plan(
        experiment=declare_response40_experiment(
            response_target_base=response_target_base,
            response_block_definitions=response_block_definitions,
            family64=family64,
        ),
        source=source,
        env=env,
    )
