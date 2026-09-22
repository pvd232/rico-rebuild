"""VIPER stage for sparse perturbation-conditioned graph prior refinement."""

from __future__ import annotations

import json

from viper.stages import StageContext, build

from rico.files import write_bytes_atomic, write_npz_compressed_atomic
from rico.priors.graph_refine import GraphRefineConfig, build_graph_refined_family64


@build(config=GraphRefineConfig)
def graph_refine_family64(context: StageContext[GraphRefineConfig]) -> None:
    """Refine Family64 with sparse multi-relation graph attention."""
    result = build_graph_refined_family64(
        gene_catalog=context.inputs["gene_catalog"],
        family64=context.inputs["family64"],
        ppi_spectral=context.inputs["ppi_spectral"],
        joung_tfatlas=context.inputs["joung_tfatlas"],
        coefficient_targets=context.inputs["coefficient_targets"],
        config=context.config,
    )
    write_npz_compressed_atomic(context.outputs["prior"], result.arrays)
    write_bytes_atomic(
        context.outputs["metadata"],
        (json.dumps(result.metadata, indent=2, sort_keys=True) + "\n").encode(),
    )
