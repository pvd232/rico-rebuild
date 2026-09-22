"""Expose direct response-SVD fitting as a VIPER Build stage."""

from viper.stages import StageContext, build

from rico.config import ResponseCoordinateConfig
from rico.domain.response_coordinates import (
    build_response_coordinates,
    write_response_coordinates,
)


@build(config=ResponseCoordinateConfig)
def response_coordinates(context: StageContext[ResponseCoordinateConfig]) -> None:
    """Fit rank-k response coordinates on FIT residual means and project TUNE."""
    coordinates = build_response_coordinates(
        context.inputs["matched_control_residuals"],
        context.inputs["matched_control_residuals_metadata"],
        context.config,
        device="cuda",
    )
    write_response_coordinates(
        context.outputs["response_coordinates"],
        context.outputs["response_coordinates_metadata"],
        coordinates,
    )
