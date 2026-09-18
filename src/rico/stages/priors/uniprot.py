"""Expose UniProt source validation as one VIPER build stage."""

from pathlib import Path

from viper.config import BuildConfig
from viper.stages import StageContext, build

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
    destination: Path = context.outputs["source_index"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(canonical_model_json_bytes(index))
    temporary.replace(destination)
