"""Publish MIL model inputs from the completed original-source measurements."""

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.mil.source_inputs import assemble_mil_inputs


@build(config=BuildConfig)
def source_dataset(context: StageContext[BuildConfig]) -> None:
    """Assemble the shared FIT response library and independently fitted biological priors."""
    assemble_mil_inputs(context.inputs, context.outputs, device="cuda")
