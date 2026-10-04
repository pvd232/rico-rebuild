"""Expose response40 reconstruction as one VIPER Build stage."""

from viper.stages import StageContext, build

from rico.config import Response40Config
from rico.domain.archive.response40 import build_response40, write_response40


@build(config=Response40Config)
def response40(context: StageContext[Response40Config]) -> None:
    """Build the fit-only historical response40 descriptor."""
    result = build_response40(
        context.inputs["response_target_base"],
        context.inputs["response_block_definitions"],
        context.inputs["family64"],
        context.config,
    )
    write_response40(
        context.outputs["response40"],
        context.outputs["response40_metadata"],
        result,
    )
