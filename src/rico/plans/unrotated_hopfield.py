"""Compile one executable rotation-free Hopfield lifecycle plan."""

from __future__ import annotations

from typing import Literal

from viper.authoring import RunPlanDraft, plan
from viper.references import GitSource
from viper.runtime import EnvSpec

from rico.experiments.unrotated_hopfield import (
    UnrotatedHopfieldSources,
    declare_unrotated_hopfield_experiment,
)


def unrotated_hopfield_plan(
    *,
    sources: UnrotatedHopfieldSources,
    source: GitSource,
    env: EnvSpec,
    variant_id: str = "variant_2_knn_k16_t020",
    device: Literal["cpu", "cuda", "mps"] = "cpu",
    experiment_id: str = "k562_unrotated_hopfield_replay",
) -> RunPlanDraft:
    """Bind unrotated sources and environment into one executable run plan for a chosen variant."""
    experiment_draft = declare_unrotated_hopfield_experiment(
        sources=sources,
        device=device,
        experiment_id=experiment_id,
    )
    return plan(
        experiment=experiment_draft,
        variant=variant_id,
        source=source,
        env=env,
    )
