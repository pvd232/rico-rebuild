"""Publish benchmark input files as completed VIPER run artifacts."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.files import write_bytes_atomic


@build(config=BuildConfig)
def publish_scoring_truth(context: StageContext[BuildConfig]) -> None:
    """Copy the canonical scoring truth into a benchmark-owned artifact."""
    write_bytes_atomic(
        context.outputs["scoring_truth"],
        context.inputs["scoring_truth"].read_bytes(),
    )
