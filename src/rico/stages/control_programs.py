"""Persist control residuals and the existing cNMF bank as native build outputs."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.config import ControlProgramBankConfig
from rico.domain.control_programs import (
    build_control_program_bank,
    build_control_residuals,
    write_control_program_bank,
    write_control_residuals,
)
from rico.domain.gene_panels import ControlProgramPanel


@build(config=BuildConfig)
def control_residuals(context: StageContext[BuildConfig]) -> None:
    """Residualize the selected controls using their declared gene panel."""
    panel = ControlProgramPanel.model_validate_json(
        context.inputs["panel"].read_bytes()
    )
    result = build_control_residuals(context.inputs["slim_atlas"], panel)
    write_control_residuals(
        context.outputs["residuals"], context.outputs["metadata"], result
    )


@build(config=ControlProgramBankConfig)
def control_program_bank(context: StageContext[ControlProgramBankConfig]) -> None:
    """Fit and save the accepted bank through the existing numerical owner."""
    fitted = build_control_program_bank(
        context.inputs["residuals"],
        context.inputs["metadata"],
        context.inputs["panel"],
        context.config,
    )
    write_control_program_bank(
        context.outputs["control_program_bank"],
        context.outputs["control_program_bank_metadata"],
        *fitted,
    )
