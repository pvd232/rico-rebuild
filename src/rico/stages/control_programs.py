"""Learn expression programs from non-targeting K562 cells."""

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
    """Remove mitochondrial and immediate-early expression effects from controls.

    The gene-wise shift makes the resulting expression nonnegative for NMF.
    """
    panel = ControlProgramPanel.model_validate_json(
        context.input_file("panel").read_bytes()
    )
    result = build_control_residuals(context.input_file("slim_atlas"), panel)
    write_control_residuals(
        context.outputs["residuals"], context.outputs["metadata"], result
    )


@build(config=ControlProgramBankConfig)
def control_program_bank(context: StageContext[ControlProgramBankConfig]) -> None:
    """Cluster NMF components across restarts and retain stable programs.

    The baseline requires a cluster in at least 9 of 12 restarts. Each
    column of the saved matrix is one consensus program. The gene
    IDs give the order required for projecting cells onto that matrix.
    """
    fitted = build_control_program_bank(
        context.input_file("residuals"),
        context.input_file("metadata"),
        context.input_file("panel"),
        context.config,
    )
    write_control_program_bank(
        context.outputs["control_program_bank"],
        context.outputs["control_program_bank_metadata"],
        *fitted,
    )
