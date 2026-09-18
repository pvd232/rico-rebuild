"""Expose K562 gene-panel construction as VIPER build stages."""

from pathlib import Path

from viper.stages import StageContext, build

from rico.cell_types.k562.atlas import CellQcRecord
from rico.cell_types.k562.gene_panels import (
    ControlProgramPanel,
    ImmediateEarlyGeneSet,
    ResponseProgramPanel,
    build_control_program_panel,
    build_immediate_early_gene_set,
    build_response_program_panel,
)
from rico.config import (
    ControlProgramPanelConfig,
    GenePanelConfig,
    ImmediateEarlyGeneConfig,
)


@build(config=ImmediateEarlyGeneConfig)
def immediate_early_genes(context: StageContext[ImmediateEarlyGeneConfig]) -> None:
    """Parse and persist the core IEG blacklist from downloaded MANTRA source."""
    record = build_immediate_early_gene_set(
        context.inputs["source"],
        context.config,
    )
    destination = context.outputs["immediate_early_genes"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(record.model_dump_json(indent=2) + "\n")


@build(config=ControlProgramPanelConfig)
def control_program_panel(context: StageContext[ControlProgramPanelConfig]) -> None:
    """Rank eligible genes on selected non-targeting cells and persist the panel."""
    qc_record = CellQcRecord.model_validate_json(context.inputs["cell_qc"].read_text())
    ieg_record = ImmediateEarlyGeneSet.model_validate_json(
        context.inputs["immediate_early_genes"].read_text()
    )
    record = build_control_program_panel(
        context.inputs["raw_atlas"],
        qc_record,
        ieg_record,
        context.config,
    )
    destination = context.outputs["control_program_panel"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(record.model_dump_json(indent=2) + "\n")


@build(config=GenePanelConfig)
def gene_panels(context: StageContext[GenePanelConfig]) -> None:
    """Build distinct control 2K and ordered GEARS 5K panel records."""
    qc_record = CellQcRecord.model_validate_json(context.inputs["cell_qc"].read_text())
    ieg_record = ImmediateEarlyGeneSet.model_validate_json(
        context.inputs["immediate_early_genes"].read_text()
    )
    control = build_control_program_panel(
        context.inputs["raw_atlas"],
        qc_record,
        ieg_record,
        context.config,
    )
    response = build_response_program_panel(
        context.inputs["gears_archive"],
        context.inputs["raw_atlas"],
        ieg_record,
        control,
        context.config,
    )
    _write_panel(context.outputs["control_program_panel"], control)
    _write_panel(context.outputs["response_program_panel"], response)


def _write_panel(
    destination: Path,
    panel: ControlProgramPanel | ResponseProgramPanel,
) -> None:
    """Write one immutable panel model to its declared stage output."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(panel.model_dump_json(indent=2) + "\n")
