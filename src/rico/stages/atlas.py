"""Expose K562 atlas operations as VIPER build stages."""

from __future__ import annotations

from viper.stages import StageContext, build

from rico.config import CellQcConfig, SlimAtlasConfig
from rico.domain.atlas import (
    CellQcRecord,
    build_slim_atlas,
    calculate_cell_qc,
)
from rico.files import write_bytes_atomic
from rico.serialization import model_json_bytes


@build(config=CellQcConfig)
def select_cells(context: StageContext[CellQcConfig]) -> None:
    """Keep all treated cells and controls passing the control-derived thresholds."""
    record = calculate_cell_qc(
        context.input_file("raw_atlas"),
        control_label=context.config.control_label,
        median_absolute_deviations=context.config.median_absolute_deviations,
        chunk_size=context.config.chunk_size,
    )
    write_bytes_atomic(context.outputs["cell_qc"], model_json_bytes(record))


@build(config=SlimAtlasConfig)
def slim_atlas(context: StageContext[SlimAtlasConfig]) -> None:
    """Write CP10K-log1p expression and the minimal retained annotations."""
    qc_record = CellQcRecord.model_validate_json(
        context.input_file("cell_qc").read_text()
    )
    build_slim_atlas(
        context.input_file("raw_atlas"),
        qc_record,
        context.outputs["slim_atlas"],
        context.config,
    )
