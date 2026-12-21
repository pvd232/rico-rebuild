"""Persist MIL chromatin evidence from original source downloads."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.priors.regulatory_evidence import build_regulatory_evidence


@build(config=BuildConfig)
def regulatory_evidence(context: StageContext[BuildConfig]) -> None:
    """Link regulatory regions to genes and fit chromatin statistics on FIT-linked regions."""
    build_regulatory_evidence(
        {name: context.input_file(name) for name in context.inputs},
        context.outputs["features"],
        context.outputs["metadata"],
    )
