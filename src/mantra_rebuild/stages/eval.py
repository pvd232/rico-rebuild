"""Execute the example eval stage."""

from mantra_rebuild.config import EvalConfig
from viper.stages import eval as eval_stage


@eval_stage(config=EvalConfig)
def eval(context) -> None:
    """Write the declared predictions output from verified inputs."""
    payload = context.inputs["model"].read_bytes()
    destination = context.outputs["predictions"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
