"""Persist MIL chromatin evidence from original source downloads."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.priors.regulatory_evidence import build_regulatory_evidence


@build(config=BuildConfig)
def regulatory_evidence(context: StageContext[BuildConfig]) -> None:
    """Keep regulatory tensors and their source/statistic record as separate artifacts."""
    build_regulatory_evidence(
        dict(context.inputs), context.outputs["features"], context.outputs["metadata"]
    )
