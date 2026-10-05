"""Reconstruct the MIL coessentiality relation from original DepMap gene effects."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.priors.depmap import build_depmap_relation


@build(config=BuildConfig)
def depmap_relation(context: StageContext[BuildConfig]) -> None:
    """Join exact Entrez IDs and preserve the source-independent graph relation."""
    build_depmap_relation(
        context.inputs["source"],
        context.inputs["catalog"],
        context.outputs["relation"],
        context.outputs["metadata"],
    )
