"""Expose K562 gene-identity construction as one VIPER build stage."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.identifiers import build_k562_gene_catalog
from rico.files import write_bytes_atomic
from rico.serialization import canonical_model_json_bytes


@build(config=BuildConfig)
def gene_catalog(context: StageContext[BuildConfig]) -> None:
    """Write the catalog, source crosswalk, and UniProt request manifest."""
    catalog, identity_map, request_manifest = build_k562_gene_catalog(
        context.input_file("slim_atlas"),
        context.input_file("hgnc_complete_set"),
    )
    outputs = {
        "gene_catalog": canonical_model_json_bytes(catalog),
        "perturbation_identity_map": canonical_model_json_bytes(identity_map),
        "uniprot_request_manifest": canonical_model_json_bytes(request_manifest),
    }
    for name, payload in outputs.items():
        write_bytes_atomic(context.outputs[name], payload)
