"""Expose UniProt source validation as one VIPER build stage."""

from __future__ import annotations

from pydantic import Field
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.files import write_bytes_atomic
from rico.priors.uniprot import (
    UniProtResponsePinManifest,
    build_uniprot_source_index,
)
from rico.serialization import canonical_model_json_bytes


class UniProtSourceConfig(BuildConfig):
    """Bind expected provider response identities as authored configuration."""

    response_pins: UniProtResponsePinManifest = Field(
        description="Expected UniProt response bodies for the catalog-derived requests."
    )


@build(config=UniProtSourceConfig)
def index_uniprot_sources(context: StageContext[UniProtSourceConfig]) -> None:
    """Validate all pinned response chunks and publish their coverage index."""
    response_paths = {
        name.removeprefix("response_"): context.input_file(name)
        for name in context.inputs
        if name.startswith("response_chunk_")
    }
    index = build_uniprot_source_index(
        context.input_file("request_manifest"),
        context.config.response_pins,
        response_paths,
    )
    write_bytes_atomic(
        context.outputs["source_index"], canonical_model_json_bytes(index)
    )
