"""Expose graph-convolutional family64 as a bounded VIPER stage."""

from __future__ import annotations

from viper.stages import StageContext, build

from rico.files import write_bytes_atomic
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import load_prior_build
from rico.priors.family64_gnn import Family64GNNConfig, assemble_family64_gnn
from rico.serialization import pretty_canonical_json_bytes
from rico.stages.priors.family64 import _write_family64_build


@build(config=Family64GNNConfig)
def family64_gnn(context: StageContext[Family64GNNConfig]) -> None:
    """Train a graph-convolutional family64 artifact without hold response truth."""
    catalog = load_gene_catalog(context.inputs["gene_catalog"])
    block_names = tuple(
        dict.fromkeys((*context.config.source_names, "ppi_spectral", "joung_tfatlas"))
    )
    blocks = {
        name: load_prior_build(context.inputs[name], catalog=catalog)
        for name in block_names
    }
    result = assemble_family64_gnn(
        catalog,
        blocks,
        context.inputs["split_identity"],
        context.inputs["coefficient_targets"],
        context.config,
        curated_edges_path=context.inputs.get("curated_grn_edges"),
    )
    _write_family64_build(context.outputs["prior"], result.family64)
    write_bytes_atomic(
        context.outputs["metadata"],
        pretty_canonical_json_bytes(
            {
                "family64": result.family64.metadata.model_dump(mode="json"),
                "graph_encoder": result.graph_metadata,
            }
        ),
    )
