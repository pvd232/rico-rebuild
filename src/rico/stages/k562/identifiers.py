"""Expose K562 gene-identity construction as one VIPER build stage."""

from pathlib import Path

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.cell_types.k562.identifiers import build_k562_gene_catalog
from rico.serialization import canonical_model_json_bytes


@build(config=BuildConfig)
def gene_catalog(context: StageContext[BuildConfig]) -> None:
    """Write the catalog, source crosswalk, and UniProt request manifest."""
    catalog, identity_map, request_manifest = build_k562_gene_catalog(
        context.inputs["slim_atlas"],
        context.inputs["hgnc_complete_set"],
    )
    outputs = {
        "gene_catalog": canonical_model_json_bytes(catalog),
        "perturbation_identity_map": canonical_model_json_bytes(identity_map),
        "uniprot_request_manifest": canonical_model_json_bytes(request_manifest),
    }
    for name, payload in outputs.items():
        _write_atomic(context.outputs[name], payload)


def _write_atomic(destination: Path, payload: bytes) -> None:
    """Publish one complete stage output through an atomic file replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(destination)
