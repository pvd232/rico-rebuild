"""Execute the example diagnostic stage."""

from mantra_rebuild.config import DiagnosticConfig
from viper.stages import diagnostic as diagnostic_stage


@diagnostic_stage(config=DiagnosticConfig)
def diagnostic(context) -> None:
    """Write the declared report output from verified inputs."""
    source = next(iter(context.inputs.values()))
    payload = source.read_bytes()
    destination = context.outputs["report"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
