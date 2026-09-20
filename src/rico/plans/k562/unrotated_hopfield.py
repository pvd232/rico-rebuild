"""Compile one executable rotation-free Hopfield lifecycle plan."""

from __future__ import annotations

from typing import Literal

from viper.authoring import RunPlanDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.k562.unrotated_hopfield import (
    UnrotatedHopfieldSources,
    declare_unrotated_hopfield_experiment,
)


def unrotated_hopfield_plan(
    *,
    sources: UnrotatedHopfieldSources,
    source: GitSource,
    env: EnvSpec,
    device: Literal["cpu", "cuda"] = "cpu",
    experiment_id: str = "k562_unrotated_hopfield_replay",
    variant_id: str | None = None,
    variant_ids: tuple[str, ...] | None = None,
) -> RunPlanDraft:
    """Bind unrotated sources and environment into one executable run plan."""
    return plan(
        experiment=declare_unrotated_hopfield_experiment(
            sources=sources,
            device=device,
            experiment_id=experiment_id,
            variant_id=variant_id,
            variant_ids=variant_ids,
        ),
        source=source,
        env=env,
    )
