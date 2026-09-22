"""Bind the canonical K562 direct response-SVD experiment for execution."""

from viper.authoring import RunPlanDraft, StageInputDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.response_coordinates import (
    declare_response_coordinate_experiment,
)


def response_coordinate_plan(
    *,
    matched_control_residuals: StageInputDraft,
    matched_control_residuals_metadata: StageInputDraft,
    source: GitSource,
    env: EnvSpec,
) -> RunPlanDraft:
    """Bind source and runtime to the FIT-only direct response-SVD fit."""
    return plan(
        experiment=declare_response_coordinate_experiment(
            matched_control_residuals=matched_control_residuals,
            matched_control_residuals_metadata=matched_control_residuals_metadata,
        ),
        source=source,
        env=env,
    )
