"""Expose canonical K562 H5AD reader comparison as a VIPER diagnostic."""

from rico.cell_types.k562.fast_h5ad import compare_fast_h5ad
from rico.config import FastH5ADComparisonConfig
from viper.stages import diagnostic


@diagnostic(config=FastH5ADComparisonConfig)
def compare_h5ad_readers(context) -> None:
    """Persist matched correctness and timing evidence for both readers."""
    record = compare_fast_h5ad(
        context.inputs["slim_atlas"],
        seed=context.config.seed,
        row_count=context.config.row_count,
        gene_count=context.config.gene_count,
        iterations=context.config.iterations,
        missing_gene_id=context.config.missing_gene_id,
    )
    destination = context.outputs["comparison"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(record.model_dump_json(indent=2) + "\n")
