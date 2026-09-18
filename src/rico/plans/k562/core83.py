"""Compile one executable exact-v1938 core83 plan."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.k562.core83 import declare_core83_experiment


def core83_plan(
    *,
    response_target_base: StageInputDraft,
    response_target_base_metadata: StageInputDraft,
    ctrl19_holdout: StageInputDraft,
    ctrl19_holdout_metadata: StageInputDraft,
    source: GitSource,
    env: EnvSpec,
) -> RunPlanDraft:
    """Bind source-derived coefficients and legal ctrl19 rows to core83."""
    return plan(
        experiment=declare_core83_experiment(
            response_target_base=response_target_base,
            response_target_base_metadata=response_target_base_metadata,
            ctrl19_holdout=ctrl19_holdout,
            ctrl19_holdout_metadata=ctrl19_holdout_metadata,
        ),
        source=source,
        env=env,
    )
