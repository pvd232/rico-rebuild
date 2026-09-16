"""Expose K562 gene-panel construction as VIPER build stages."""

from rico.cell_types.k562.atlas import CellQcRecord
from rico.cell_types.k562.gene_panels import (
    ImmediateEarlyGeneSet,
    build_control_program_panel,
    build_immediate_early_gene_set,
)
from rico.config import ControlProgramPanelConfig, ImmediateEarlyGeneConfig
from viper.stages import build


@build(config=ImmediateEarlyGeneConfig)
def immediate_early_genes(context) -> None:
    """Persist the core IEG blacklist with its retained MANTRA source."""
    record = build_immediate_early_gene_set()
    if record.source_commit != context.config.source_commit:
        raise ValueError(
            "configured IEG source commit differs from the retained record"
        )
    destination = context.outputs["immediate_early_genes"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(record.model_dump_json(indent=2) + "\n")


@build(config=ControlProgramPanelConfig)
def control_program_panel(context) -> None:
    """Rank eligible genes on selected non-targeting cells and persist the panel."""
    qc_record = CellQcRecord.model_validate_json(context.inputs["cell_qc"].read_text())
    ieg_record = ImmediateEarlyGeneSet.model_validate_json(
        context.inputs["immediate_early_genes"].read_text()
    )
    record = build_control_program_panel(
        context.inputs["raw_atlas"],
        qc_record,
        ieg_record,
        control_label=context.config.control_label,
        n_top_genes=context.config.n_top_genes,
        span=context.config.span,
    )
    destination = context.outputs["control_program_panel"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(record.model_dump_json(indent=2) + "\n")
