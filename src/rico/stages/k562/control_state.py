"""Expose K562 control-state projection and transport as VIPER Build stages."""

from viper.stages import StageContext, build

from rico.config import (
    ControlStateProjectionConfig,
    MatchedControlTransportConfig,
)
from rico.domain.k562.control_state import (
    build_control_state_projection,
    write_control_state_projection,
)
from rico.domain.k562.transport_residuals import (
    build_matched_control_residuals,
    write_matched_control_residuals,
)


@build(config=ControlStateProjectionConfig)
def control_state_projection(
    context: StageContext[ControlStateProjectionConfig],
) -> None:
    """Project eligible K562 cells onto the ordered ctrl19 program bank."""
    projection = build_control_state_projection(
        context.inputs["slim_atlas"],
        context.inputs["control_program_bank"],
        context.inputs["control_program_bank_metadata"],
        context.inputs["perturbation_splits"],
        context.config,
        device="cuda",
    )
    write_control_state_projection(
        context.outputs["control_state"],
        context.outputs["control_state_metadata"],
        projection,
    )


@build(config=MatchedControlTransportConfig)
def matched_control_residuals(
    context: StageContext[MatchedControlTransportConfig],
) -> None:
    """Build fit-and-tune response residuals using ctrl19 transport."""
    residuals = build_matched_control_residuals(
        context.inputs["slim_atlas"],
        context.inputs["control_state"],
        context.inputs["control_state_metadata"],
        context.inputs["response_program_panel"],
        context.inputs["perturbation_splits"],
        context.config,
        device="cuda",
    )
    write_matched_control_residuals(
        context.outputs["matched_control_residuals"],
        context.outputs["matched_control_residual_cells"],
        context.outputs["matched_control_residuals_metadata"],
        residuals,
    )
