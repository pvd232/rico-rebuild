"""Expose response-program construction as a VIPER build stage."""

from viper.stages import StageContext, build

from rico.config import ResponseProgramBankConfig
from rico.domain.k562.response_programs import (
    build_response_program_bank,
    write_response_program_bank,
)


@build(config=ResponseProgramBankConfig)
def response_program_bank(
    context: StageContext[ResponseProgramBankConfig],
) -> None:
    """Build and persist one configured response-program bank."""

    bank = build_response_program_bank(
        context.inputs["matched_control_residuals"],
        context.inputs["matched_control_residuals_metadata"],
        context.inputs["response_program_panel"],
        context.config,
        device="cuda",
    )
    write_response_program_bank(
        context.outputs["response_program_bank"],
        context.outputs["response_program_bank_metadata"],
        bank,
    )
