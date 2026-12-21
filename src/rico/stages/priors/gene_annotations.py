"""Build the selected model's annotation matrix directly from biological sources."""

from __future__ import annotations

import json

import numpy as np
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.identifiers import UniProtFeatureRequestManifest
from rico.hashing import sha256_bytes, sha256_file
from rico.identifiers import GeneCatalog
from rico.priors.gene_annotations import COLUMN_COUNTS, GeneAnnotations
from rico.priors.uniprot import UniProtFeatureSourceIndex, parse_uniprot_feature_rows
from rico.serialization import canonical_model_json_bytes


@build(config=BuildConfig)
def gene_annotations(context: StageContext[BuildConfig]) -> None:
    """Build gene-by-term membership in catalog order from the pinned HGNC and UniProt files."""
    catalog_bytes = context.input_file("catalog").read_bytes()
    catalog = GeneCatalog.model_validate_json(catalog_bytes)
    manifest = context.input_file("request_manifest").read_bytes()
    requests = UniProtFeatureRequestManifest.model_validate_json(manifest)
    coverage = context.input_file("source_index").read_bytes()
    index = UniProtFeatureSourceIndex.model_validate_json(coverage)
    if (
        index.catalog_sha256 != sha256_bytes(canonical_model_json_bytes(catalog))
        or index.catalog_sha256 != requests.catalog_sha256
        or index.request_manifest_sha256 != sha256_bytes(manifest)
        or index.accession_list_sha256 != requests.accession_list_sha256
    ):
        raise ValueError(
            "UniProt coverage index belongs to another catalog or request set"
        )

    # Read each chunk once. A missing or substituted file must fail before
    # an absent annotation can be interpreted as a zero in the design.
    expected = {"response_" + c.request_id for c in requests.chunks}
    if set(context.inputs) != expected | {
        "catalog",
        "request_manifest",
        "source_index",
        "hgnc_complete_set",
    }:
        raise ValueError("Annotation inputs differ from the UniProt request manifest")
    hgnc = context.input_file("hgnc_complete_set").read_bytes()
    hashes = {
        "catalog": sha256_bytes(catalog_bytes),
        "request_manifest": sha256_bytes(manifest),
        "source_index": sha256_bytes(coverage),
        "hgnc_complete_set": sha256_bytes(hgnc),
    }
    rows = []
    for request, chunk in zip(requests.chunks, index.chunks, strict=True):
        name = "response_" + request.request_id
        body = context.input_file(name).read_bytes()
        hashes[name] = sha256_bytes(body)
        if (
            request.request_id != chunk.request_id
            or request.accessions != chunk.requested_accessions
            or len(body) != chunk.bytes
            or hashes[name] != chunk.sha256
        ):
            raise ValueError(f"UniProt request or file changed for {name}")
        parsed = parse_uniprot_feature_rows(body)
        if tuple(row.accession for row in parsed) != chunk.returned_accessions:
            raise ValueError(f"UniProt accession coverage changed for {name}")
        rows.extend(parsed)
    result = GeneAnnotations.from_sources(
        catalog,
        hgnc,
        {
            assignment.hgnc_id: assignment.accessions
            for assignment in requests.gene_accessions
        },
        rows,
        hashes,
    )
    counts = {
        prefix: sum(term.startswith(prefix) for term in result.columns)
        for prefix in COLUMN_COUNTS
    }
    if counts != COLUMN_COUNTS:
        raise ValueError(
            f"Annotation vocabulary differs from the selected model: {counts}"
        )
    np.savez_compressed(
        context.outputs["memberships"],
        hgnc_ids=np.asarray([gene.hgnc_id for gene in catalog.genes]),
        columns=np.asarray(result.columns),
        matrix=result.matrix,
    )
    context.outputs["metadata"].write_text(
        json.dumps(
            {
                "columns": counts,
                "source_hashes": result.source_hashes,
                "memberships_sha256": sha256_file(context.outputs["memberships"]),
            },
            indent=2,
        )
        + "\n"
    )
