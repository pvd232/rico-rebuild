"""Publish MIL model inputs from the completed original-source measurements."""

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.mil.process_inputs import replace_process_inputs
from rico.domain.mil.source_inputs import assemble_mil_inputs


@build(config=BuildConfig)
def source_dataset(context: StageContext[BuildConfig]) -> None:
    """Assemble the shared FIT response library and independently fitted biological priors."""
    inputs = {name: context.input_file(name) for name in context.inputs}
    assemble_mil_inputs(inputs, context.outputs, device="cuda")


@build(config=BuildConfig)
def extend_process_prior(context: StageContext[BuildConfig]) -> None:
    """Verify a prepared native bank and replace only its process prior."""
    replace_process_inputs(
        {name: context.input_file(name) for name in context.inputs}, context.outputs
    )
