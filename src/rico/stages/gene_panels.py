"""Expose K562 gene-panel construction as VIPER build stages."""

from __future__ import annotations

from pathlib import Path

from viper.stages import StageContext, build

from rico.config import (
    ControlProgramPanelConfig,
    GenePanelConfig,
    ImmediateEarlyGeneConfig,
)
from rico.domain.atlas import CellQcRecord
from rico.domain.gene_panels import (
    ControlProgramPanel,
    ImmediateEarlyGeneSet,
    RecoveredResponseAxis,
    ResponseProgramPanel,
    build_control_program_panel,
    build_immediate_early_gene_set,
    build_response_program_panel,
    build_response_program_panel_from_axis,
)
from rico.files import write_bytes_atomic
from rico.serialization import model_json_bytes


@build(config=ImmediateEarlyGeneConfig)
def immediate_early_genes(context: StageContext[ImmediateEarlyGeneConfig]) -> None:
    """Parse and persist the core IEG blacklist from downloaded MANTRA source."""
    record = build_immediate_early_gene_set(
        context.input_file("source"),
        context.config,
    )
    write_bytes_atomic(
        context.outputs["immediate_early_genes"], model_json_bytes(record)
    )


class ControlPanelInputs(ControlProgramPanelConfig):
    """Permit the same pinned exclusion record used by the combined panel stage."""

    exclusions: ImmediateEarlyGeneSet | None = None


@build(config=ControlPanelInputs)
def control_program_panel(context: StageContext[ControlPanelInputs]) -> None:
    """Rank eligible genes on selected non-targeting cells and persist the panel."""
    qc_record = CellQcRecord.model_validate_json(
        context.input_file("cell_qc").read_text()
    )
    ieg_record = context.config.exclusions or ImmediateEarlyGeneSet.model_validate_json(
        context.input_file("immediate_early_genes").read_text()
    )
    record = build_control_program_panel(
        context.input_file("raw_atlas"),
        qc_record,
        ieg_record,
        context.config,
    )
    write_bytes_atomic(
        context.outputs["control_program_panel"], model_json_bytes(record)
    )


class PanelInputs(GenePanelConfig):
    """Freeze a published exclusion list when the study supplies it directly."""

    exclusions: ImmediateEarlyGeneSet | None = None


@build(config=PanelInputs)
def response_program_panel(context: StageContext[PanelInputs]) -> None:
    """Join the declared response axis to the atlas, reusing the fitted control panel."""
    control = ControlProgramPanel.model_validate_json(
        context.input_file("control_program_panel").read_text()
    )
    exclusions = context.config.exclusions or ImmediateEarlyGeneSet.model_validate_json(
        context.input_file("immediate_early_genes").read_text()
    )
    if "recovered_axis" in context.inputs:
        reference = RecoveredResponseAxis.model_validate_json(
            context.input_file("recovered_axis").read_text()
        )
        response = build_response_program_panel_from_axis(
            reference,
            context.input_file("raw_atlas"),
            exclusions,
            control,
            context.config,
        )
    else:
        response = build_response_program_panel(
            context.input_file("gears_archive"),
            context.input_file("raw_atlas"),
            exclusions,
            control,
            context.config,
        )
    _write_panel(context.outputs["response_program_panel"], response)


@build(config=PanelInputs)
def gene_panels(context: StageContext[PanelInputs]) -> None:
    """Build distinct control 2K and ordered GEARS 5K panel records."""
    qc_record = CellQcRecord.model_validate_json(
        context.input_file("cell_qc").read_text()
    )
    ieg_record = context.config.exclusions or ImmediateEarlyGeneSet.model_validate_json(
        context.input_file("immediate_early_genes").read_text()
    )
    control = build_control_program_panel(
        context.input_file("raw_atlas"),
        qc_record,
        ieg_record,
        context.config,
    )
    response = build_response_program_panel(
        context.input_file("gears_archive"),
        context.input_file("raw_atlas"),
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
    if isinstance(panel, ResponseProgramPanel) and panel.recovered_axis_source is None:
        payload = (
            panel.model_dump_json(indent=2, exclude={"recovered_axis_source"}) + "\n"
        ).encode("utf-8")
    else:
        payload = model_json_bytes(panel)
    write_bytes_atomic(destination, payload)
