"""Expose protein-domain construction as one VIPER build stage."""

from __future__ import annotations

import numpy as np
from viper.stages import StageContext, build

from rico.config import ProteinDomainConfig
from rico.files import write_bytes_atomic, write_npz_compressed_atomic
from rico.priors.protein_domains import (
    build_protein_domains,
    load_protein_domain_inputs,
)
from rico.serialization import canonical_model_json_bytes


@build(config=ProteinDomainConfig)
def protein_domains(context: StageContext[ProteinDomainConfig]) -> None:
    """Build and publish canonical protein-domain arrays and metadata."""
    response_paths = {
        name.removeprefix("response_"): path
        for name, path in context.inputs.items()
        if name.startswith("response_chunk_")
    }
    catalog, requests, source_index, rows = load_protein_domain_inputs(
        context.inputs["gene_catalog"],
        context.inputs["request_manifest"],
        context.inputs["source_index"],
        response_paths,
    )
    result = build_protein_domains(
        catalog,
        requests,
        source_index,
        rows,
        context.config,
    )
    write_npz_compressed_atomic(
        context.outputs["protein_domains"],
        {
            "E": result.matrix,
            "mask": result.mask,
            "hgnc_ids": np.asarray(result.hgnc_ids),
        },
    )
    write_bytes_atomic(
        context.outputs["metadata"],
        canonical_model_json_bytes(result.metadata),
    )
