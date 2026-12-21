"""Expose the interaction-family rebuild as VIPER-owned build stages."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from viper.stages import StageContext, build

from rico.domain.identifiers import UniProtFeatureRequestManifest
from rico.files import write_bytes_atomic, write_npz_compressed_atomic
from rico.hashing import sha256_file
from rico.identifiers import load_gene_catalog
from rico.priors.interactions import (
    CompressionConfig,
    CorumConfig,
    PpiUnionConfig,
    UnionResult,
    build_corum,
    build_ppi_union,
    compress_ppi_spectral,
)
from rico.serialization import compact_canonical_json_bytes


def _write_npz(
    path: Path,
    matrix: np.ndarray,
    mask: np.ndarray,
    hgnc_ids: tuple[str, ...],
    **arrays: np.ndarray,
) -> str:
    write_npz_compressed_atomic(
        path,
        {
            "E": matrix,
            "mask": mask,
            "hgnc_ids": np.asarray(hgnc_ids),
            **arrays,
        },
    )
    return sha256_file(path)


@build(config=PpiUnionConfig)
def ppi_union(context: StageContext[PpiUnionConfig]) -> None:
    """Combine physical interactions and subcellular localization by HGNC identifier."""
    requests = UniProtFeatureRequestManifest.model_validate_json(
        context.input_file("request_manifest").read_bytes()
    )
    result = build_ppi_union(
        load_gene_catalog(context.input_file("gene_catalog")),
        {record.hgnc_id: record.accessions for record in requests.gene_accessions},
        {
            pin.input_name: context.input_file(pin.input_name)
            for pin in context.config.sources
        },
        context.config,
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
    write_bytes_atomic(
        context.outputs["metadata"], compact_canonical_json_bytes(metadata)
    )


@build(config=CompressionConfig)
def ppi_spectral(context: StageContext[CompressionConfig]) -> None:
    """Compress the accepted union matrix with deterministic centered SVD."""
    with (
        context.input_file("ppi_union").open() as stream,
        np.load(stream, allow_pickle=False) as payload,
    ):
        metadata = json.loads(context.input_file("ppi_union_metadata").read_bytes())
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
    write_bytes_atomic(
        context.outputs["metadata"],
        compact_canonical_json_bytes({**result.metadata, "artifact_sha256": digest}),
    )


@build(config=CorumConfig)
def corum(context: StageContext[CorumConfig]) -> None:
    """Build deterministic CORUM membership features on the accepted union axis."""
    catalog = load_gene_catalog(context.input_file("gene_catalog"))
    requests = UniProtFeatureRequestManifest.model_validate_json(
        context.input_file("request_manifest").read_bytes()
    )
    accessions = {
        record.hgnc_id: record.accessions for record in requests.gene_accessions
    }
    union_metadata = json.loads(context.input_file("ppi_union_metadata").read_bytes())
    result = build_corum(
        catalog,
        accessions,
        context.input_file(context.config.source.input_name),
        union_metadata,
        context.config,
    )
    digest = _write_npz(
        context.outputs["corum"], result.matrix, result.mask, result.hgnc_ids
    )
    write_bytes_atomic(
        context.outputs["metadata"],
        compact_canonical_json_bytes({**result.metadata, "artifact_sha256": digest}),
    )
