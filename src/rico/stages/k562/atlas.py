"""Expose K562 atlas operations as VIPER build stages."""

from viper.stages import StageContext, build

from rico.cell_types.k562.atlas import (
    CellQcRecord,
    build_slim_atlas,
    calculate_cell_qc,
)
from rico.config import CellQcConfig, SlimAtlasConfig


@build(config=CellQcConfig)
def select_cells(context: StageContext[CellQcConfig]) -> None:
    """Persist the only cell set accepted by the declared quality-control policy."""
    record = calculate_cell_qc(
        context.inputs["raw_atlas"],
        mitochondrial_ceiling_percent=context.config.mitochondrial_ceiling_percent,
        median_absolute_deviations=context.config.median_absolute_deviations,
        chunk_size=context.config.chunk_size,
    )
    destination = context.outputs["cell_qc"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(record.model_dump_json(indent=2) + "\n")


@build(config=SlimAtlasConfig)
def slim_atlas(context: StageContext[SlimAtlasConfig]) -> None:
    """Write CP10K-log1p expression and the minimal retained annotations."""
    qc_record = CellQcRecord.model_validate_json(context.inputs["cell_qc"].read_text())
    build_slim_atlas(
        context.inputs["raw_atlas"],
        qc_record,
        context.outputs["slim_atlas"],
        target_sum=context.config.target_sum,
        obs_fields=context.config.obs_fields,
        var_fields=context.config.var_fields,
    )
