"""Expose response-coordinate fitting as a VIPER Build stage."""

from viper.stages import StageContext, build

from rico.config import ResponseCoordinateConfig
from rico.domain.k562.response_coordinates import (
    build_response_coordinates,
    write_response_coordinates,
)


@build(config=ResponseCoordinateConfig)
def response_coordinates(context: StageContext[ResponseCoordinateConfig]) -> None:
    """Fit and persist the ordered fit-plus-tune response coordinates."""
    coordinates = build_response_coordinates(
        context.inputs["matched_control_residuals"],
        context.inputs["matched_control_residual_cells"],
        context.inputs["matched_control_residuals_metadata"],
        context.inputs["response_program_bank"],
        context.inputs["response_program_bank_metadata"],
        context.config,
        device="cuda",
    )
    write_response_coordinates(
        context.outputs["response_coordinates"],
        context.outputs["response_coordinates_metadata"],
        coordinates,
    )
