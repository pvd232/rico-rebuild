"""Expose protein-domain construction as one VIPER build stage."""

from pathlib import Path

import numpy as np
from viper.stages import StageContext, build

from rico.config import ProteinDomainConfig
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
    _write_npz_atomic(
        context.outputs["protein_domains"],
        result.matrix,
        result.mask,
        np.asarray(result.hgnc_ids),
    )
    _write_atomic(
        context.outputs["metadata"],
        canonical_model_json_bytes(result.metadata),
    )


def _write_npz_atomic(
    destination: Path,
    matrix: np.ndarray,
    mask: np.ndarray,
    hgnc_ids: np.ndarray,
) -> None:
    """Write one deterministic compressed NumPy archive atomically."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, E=matrix, mask=mask, hgnc_ids=hgnc_ids)
    temporary.replace(destination)


def _write_atomic(destination: Path, payload: bytes) -> None:
    """Write one complete metadata file through an atomic replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(destination)
