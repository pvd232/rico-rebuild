"""Build the selected model's annotation matrix directly from biological sources."""

from __future__ import annotations

import json

import numpy as np
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.identifiers import UniProtFeatureRequestManifest
from rico.hashing import sha256_bytes, sha256_file
from rico.identifiers import load_gene_catalog
from rico.priors.modern_annotations import ModernGeneAnnotations
from rico.priors.uniprot import UniProtFeatureSourceIndex, read_uniprot_feature_rows
from rico.serialization import canonical_model_json_bytes


@build(config=BuildConfig)
def modern_annotations(context: StageContext[BuildConfig]) -> None:
    """Authenticate provider rows and persist the complete 6,757-column model design."""
    catalog = load_gene_catalog(context.input_file("catalog"))
    requests = UniProtFeatureRequestManifest.model_validate_json(
        context.inputs["request_manifest"].read_bytes()
    )
    index = UniProtFeatureSourceIndex.model_validate_json(
        context.inputs["source_index"].read_bytes()
    )
    if index.catalog_sha256 != sha256_bytes(
        canonical_model_json_bytes(catalog)
    ) or index.request_manifest_sha256 != sha256_file(
        context.inputs["request_manifest"]
    ):
        raise ValueError(
            "UniProt coverage index belongs to another catalog or request set"
        )
    responses = {
        name.removeprefix("response_"): path
        for name, path in context.inputs.items()
        if name.startswith("response_chunk_")
    }
    if set(responses) != {chunk.request_id for chunk in index.chunks}:
        raise ValueError("Annotation responses differ from the verified UniProt chunks")
    rows = []
    for chunk in index.chunks:
        path = responses[chunk.request_id]
        if path.stat().st_size != chunk.bytes or sha256_file(path) != chunk.sha256:
            raise ValueError("UniProt response changed after coverage verification")
        rows.extend(read_uniprot_feature_rows(path))
    result = ModernGeneAnnotations.from_sources(
        catalog,
        context.inputs["hgnc_complete_set"].read_bytes(),
        {
            assignment.hgnc_id: assignment.accessions
            for assignment in requests.gene_accessions
        },
        rows,
        {name: sha256_file(path) for name, path in context.inputs.items()},
    )
    counts = {
        prefix: sum(term.startswith(prefix) for term in result.columns)
        for prefix in ("HGNC_GROUP:", "GO:", "KW:")
    }
    if counts != {"HGNC_GROUP:": 676, "GO:": 5628, "KW:": 453}:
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
        json.dumps({"columns": counts, "source_hashes": result.source_hashes}, indent=2)
        + "\n"
    )
