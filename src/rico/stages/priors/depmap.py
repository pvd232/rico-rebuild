"""Reconstruct the MIL coessentiality relation from original DepMap gene effects."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.priors.depmap import build_depmap_relation


@build(config=BuildConfig)
def depmap_relation(context: StageContext[BuildConfig]) -> None:
    """Use Entrez IDs to join DepMap gene effects to the K562 catalog."""
    build_depmap_relation(
        context.input_file("source"),
        context.input_file("catalog"),
        context.outputs["relation"],
        context.outputs["metadata"],
    )
