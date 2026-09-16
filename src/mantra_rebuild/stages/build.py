"""Execute the example build stage."""

from mantra_rebuild.config import BuildConfig
from viper.stages import build as build_stage


@build_stage(config=BuildConfig)
def build(context) -> None:
    """Write the declared result output from verified inputs."""
    source = next(iter(context.inputs.values()))
    payload = source.read_bytes()
    destination = context.outputs["result"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
