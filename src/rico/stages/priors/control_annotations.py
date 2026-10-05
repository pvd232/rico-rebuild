"""Reconstruct the control predictor's HGNC and UniProt feature vocabulary."""

from __future__ import annotations

import numpy as np
from viper.stages import StageContext, build

from rico.domain.identifiers import UniProtFeatureRequestManifest
from rico.hashing import sha256_bytes, sha256_file
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import GeneFamilyConfig, build_gene_family
from rico.priors.uniprot import UniProtFeatureSourceIndex, read_uniprot_feature_rows
from rico.serialization import canonical_model_json_bytes


@build(config=GeneFamilyConfig)
def control_annotations(context: StageContext[GeneFamilyConfig]) -> None:
    """Keep the separate 8,810-column control prior and its source identities."""
    catalog = load_gene_catalog(context.inputs["catalog"])
    request_path = context.inputs["request_manifest"]
    requests = UniProtFeatureRequestManifest.model_validate_json(
        request_path.read_bytes()
    )
    index = UniProtFeatureSourceIndex.model_validate_json(
        context.inputs["source_index"].read_bytes()
    )
    if index.catalog_sha256 != sha256_bytes(canonical_model_json_bytes(catalog)) or (
        index.request_manifest_sha256 != sha256_file(request_path)
    ):
        raise ValueError("Control UniProt source index belongs to another catalog")
    responses = {
        name.removeprefix("response_"): path
        for name, path in context.inputs.items()
        if name.startswith("response_chunk_")
    }
    if set(responses) != {chunk.request_id for chunk in index.chunks}:
        raise ValueError("Control UniProt source chunks differ from the coverage index")
    rows = []
    for chunk in index.chunks:
        path = responses[chunk.request_id]
        if path.stat().st_size != chunk.bytes or sha256_file(path) != chunk.sha256:
            raise ValueError(
                "Control UniProt source changed after coverage verification"
            )
        rows.extend(read_uniprot_feature_rows(path))
    prior = build_gene_family(
        catalog,
        context.inputs["hgnc_complete_set"].read_bytes(),
        requests,
        tuple(rows),
        context.config,
    )
    if prior.matrix.shape != (len(catalog.genes), 8810):
        raise ValueError(
            "Control gene-family vocabulary differs from the adopted prior"
        )
    np.savez_compressed(
        context.outputs["gene_family"],
        E=prior.matrix,
        mask=prior.mask,
        hgnc_ids=np.asarray(prior.hgnc_ids),
        columns=np.asarray(prior.metadata.columns),
    )
    context.outputs["metadata"].write_bytes(canonical_model_json_bytes(prior.metadata))
