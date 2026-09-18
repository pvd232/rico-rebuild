"""Bind held-out ctrl19 estimation for execution."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.domain.k562.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.experiments.k562.ctrl19_holdout import (
    declare_ctrl19_holdout_experiment,
)


def ctrl19_holdout_plan(
    *,
    control_state: StageInputDraft,
    perturbation_splits: StageInputDraft,
    family64: StageInputDraft,
    source: GitSource,
    env: EnvSpec,
    config: Ctrl19HoldoutConfig,
) -> RunPlanDraft:
    return plan(
        experiment=declare_ctrl19_holdout_experiment(
            control_state=control_state,
            perturbation_splits=perturbation_splits,
            family64=family64,
            config=config,
        ),
        source=source,
        env=env,
    )
