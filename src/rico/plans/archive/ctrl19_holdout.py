"""Bind held-out ctrl19 estimation for execution."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig
from rico.experiments.ctrl19_holdout import (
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
    experiment_id: str = "k562_control_state_holdout",
) -> RunPlanDraft:
    return plan(
        experiment=declare_ctrl19_holdout_experiment(
            control_state=control_state,
            perturbation_splits=perturbation_splits,
            family64=family64,
            config=config,
            experiment_id=experiment_id,
        ),
        source=source,
        env=env,
    )
