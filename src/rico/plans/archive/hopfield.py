"""Bind the source-derived v1938 Hopfield experiment to source and runtime."""

from typing import Literal

from viper.authoring import RunPlanDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.hopfield import (
    HopfieldSourceArtifacts,
    declare_hopfield_experiment,
)


def hopfield_plan(
    *,
    sources: HopfieldSourceArtifacts,
    source: GitSource,
    env: EnvSpec,
    device: Literal["cpu", "cuda", "mps"] = "cpu",
) -> RunPlanDraft:
    """Return one executable plan for the declared source and artifact bundle."""

    return plan(
        experiment=declare_hopfield_experiment(sources, device=device),
        source=source,
        env=env,
    )
