"""Connect workspace stages to typed output declarations."""

from mantra_rebuild.artifact_loaders.bytes_file import load as load_bytes
from mantra_rebuild.artifact_loaders.resume_state import load as load_resume_state
from mantra_rebuild.config import TrainConfig
from mantra_rebuild.stages.train import train, training_loss
from viper.authoring import input, stage
from viper.config import MetricConfig
from viper.metrics import measure, min
from viper.outputs import TrainOutputs, output


def declare_training():
    """Declare the example training stage and its required outputs."""
    loss = measure(training_loss, config=MetricConfig())
    return stage(
        train,
        config=TrainConfig(),
        inputs=(input("dataset", path="inputs/train.csv", data_role="training"),),
        outputs=TrainOutputs(
            model=output(
                path="model.bin",
                loader=load_bytes,
                data_role="training",
            ),
            resume_state=output(
                path="resume_state.pt",
                loader=load_resume_state,
                data_role="training",
            ),
        ),
        metrics=(loss,),
        objective=min(loss),
    )
