"""Execute the example embed stage."""

from mantra_rebuild.config import EmbedConfig
from viper.stages import embed as embed_stage


@embed_stage(config=EmbedConfig)
def embed(context) -> None:
    """Write the declared embedding output from verified inputs."""
    source = next(iter(context.inputs.values()))
    payload = source.read_bytes()
    destination = context.outputs["embedding"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
