"""Expose the interaction-family rebuild as VIPER-owned build stages."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from viper.stages import StageContext, build

from rico.cell_types.k562.identifiers import UniProtFeatureRequestManifest
from rico.identifiers import GeneCatalog
from rico.priors.interactions import (
    CompressionConfig,
    CorumConfig,
    PpiUnionConfig,
    UnionResult,
    build_corum,
    build_ppi_union,
    canonical_json_bytes,
    compress_ppi_spectral,
    sha256_file,
)


def _read_catalog(path: Path) -> GeneCatalog:
    return GeneCatalog.model_validate_json(path.read_bytes())


def _write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def _write_npz(
    path: Path,
    matrix: np.ndarray,
    mask: np.ndarray,
    hgnc_ids: tuple[str, ...],
    **arrays: np.ndarray,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        # NumPy's stub reserves every keyword for allow_pickle even though the
        # runtime API accepts arbitrary names for arrays stored in the archive.
        np.savez_compressed(
            stream,
            E=matrix,
            mask=mask,
            hgnc_ids=np.asarray(hgnc_ids),
            **arrays,  # pyright: ignore[reportArgumentType]
        )
    temporary.replace(path)
    return sha256_file(path)


@build(config=PpiUnionConfig)
def ppi_union(context: StageContext[PpiUnionConfig]) -> None:
    """Build the union directly from the pinned primitive source artifacts."""
    result = build_ppi_union(
        _read_catalog(context.inputs["gene_catalog"]), context.inputs, context.config
    )
    edges = result.edges
    edge_arrays = {
        "source_index": np.asarray(
            [edge.source_index for edge in edges], dtype=np.int8
        ),
        "raw_record_id": np.asarray(
            [edge.raw_record_id for edge in edges], dtype=np.int64
        ),
        "row_a": np.asarray([edge.row_a for edge in edges], dtype=np.int32),
        "row_b": np.asarray([edge.row_b for edge in edges], dtype=np.int32),
        "weight": np.asarray([edge.weight for edge in edges], dtype=np.float32),
        "degree_weight": np.asarray(
            [edge.degree_weight for edge in edges], dtype=np.float32
        ),
    }
    union_digest = _write_npz(
        context.outputs["ppi_union"], result.matrix, result.mask, result.hgnc_ids
    )
    edge_digest = _write_npz(
        context.outputs["edges"],
        np.empty((0, 0), dtype=np.float32),
        np.empty(0, dtype=bool),
        (),
        **edge_arrays,
    )
    metadata = {
        **result.metadata,
        "artifact_sha256": union_digest,
        "edge_artifact_sha256": edge_digest,
    }
    _write_atomic(context.outputs["metadata"], canonical_json_bytes(metadata))


@build(config=CompressionConfig)
def ppi_spectral(context: StageContext[CompressionConfig]) -> None:
    """Compress the accepted union matrix with deterministic centered SVD."""
    with np.load(context.inputs["ppi_union"], allow_pickle=False) as payload:
        metadata = json.loads(context.inputs["ppi_union_metadata"].read_text())
        union = UnionResult(
            np.asarray(payload["E"]),
            np.asarray(payload["mask"]),
            tuple(payload["hgnc_ids"].tolist()),
            metadata,
            (),
        )
    result = compress_ppi_spectral(union, context.config)
    digest = _write_npz(
        context.outputs["ppi_spectral"], result.matrix, result.mask, result.hgnc_ids
    )
    _write_atomic(
        context.outputs["metadata"],
        canonical_json_bytes({**result.metadata, "artifact_sha256": digest}),
    )


@build(config=CorumConfig)
def corum(context: StageContext[CorumConfig]) -> None:
    """Build deterministic CORUM membership features on the accepted union axis."""
    catalog = _read_catalog(context.inputs["gene_catalog"])
    requests = UniProtFeatureRequestManifest.model_validate_json(
        context.inputs["request_manifest"].read_bytes()
    )
    accessions = {
        record.hgnc_id: record.accessions for record in requests.gene_accessions
    }
    union_metadata = json.loads(context.inputs["ppi_union_metadata"].read_text())
    result = build_corum(
        catalog,
        accessions,
        context.inputs[context.config.source.input_name],
        union_metadata,
        context.config,
    )
    digest = _write_npz(
        context.outputs["corum"], result.matrix, result.mask, result.hgnc_ids
    )
    _write_atomic(
        context.outputs["metadata"],
        canonical_json_bytes({**result.metadata, "artifact_sha256": digest}),
    )
