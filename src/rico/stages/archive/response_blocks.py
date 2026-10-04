"""Expose response-block definition reconstruction as a VIPER Build stage."""

from viper.stages import StageContext, build

from rico.config import ResponseBlockConfig
from rico.domain.archive.response_blocks import (
    build_response_block_definitions,
    write_response_block_definitions,
)


@build(config=ResponseBlockConfig)
def response_block_definitions(context: StageContext[ResponseBlockConfig]) -> None:
    """Reconstruct and persist definitions from one ordered response-program bank."""
    definitions = build_response_block_definitions(
        context.inputs["response_program_bank"],
        context.inputs["response_program_bank_metadata"],
        context.config,
        device="cuda",
    )
    write_response_block_definitions(
        context.outputs["response_block_definitions"],
        context.outputs["response_block_definitions_metadata"],
        definitions,
    )
