"""Run MANTRA atlas quality control and reduction as VIPER build stages."""

from mantra_rebuild.atlas import CellQcRecord, build_slim_atlas, calculate_cell_qc
from mantra_rebuild.config import CellQcConfig, SlimAtlasConfig
from viper.stages import build


@build(config=CellQcConfig)
def select_cells(context) -> None:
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
def slim_atlas(context) -> None:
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
