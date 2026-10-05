"""Expose UniProt source validation as one VIPER build stage."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.files import write_bytes_atomic
from rico.priors.uniprot import build_uniprot_source_index
from rico.serialization import canonical_model_json_bytes


@build(config=BuildConfig)
def index_uniprot_sources(context: StageContext[BuildConfig]) -> None:
    """Validate all pinned response chunks and publish their coverage index."""
    response_paths = {
        name.removeprefix("response_"): path
        for name, path in context.inputs.items()
        if name.startswith("response_chunk_")
    }
    index = build_uniprot_source_index(
        context.inputs["request_manifest"],
        context.inputs["response_pins"],
        response_paths,
    )
    write_bytes_atomic(
        context.outputs["source_index"], canonical_model_json_bytes(index)
    )
