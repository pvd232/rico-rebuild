"""Execute the example train stage."""

from mantra_rebuild.config import TrainConfig
from viper.metrics import metric
from viper.stages import train as train_stage


@metric(metric_id="training_loss", mode="stateless")
def training_loss(context, values) -> float:
    """Return the mean loss recorded by the example training stage."""
    return float(sum(values) / len(values))


@train_stage(config=TrainConfig)
def train(context) -> None:
    """Write the declared model output from verified inputs."""
    source = next(iter(context.inputs.values()))
    payload = b""
    for _ in range(context.config.epochs):
        payload = source.read_bytes()
    destination = context.outputs["model"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    context.outputs["resume_state"].write_bytes(b"resume")
    context.metrics["training_loss"].record([0.0], epoch=0, step=1)
