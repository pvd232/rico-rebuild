"""Build the selected STRING functional graph from declared downloads."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.control_state import PerturbationSplitOrder
from rico.priors.string import string_matrix


@build(config=BuildConfig)
def string_interactions(context: StageContext[BuildConfig]) -> None:
    """Persist the mapped gene graph and its source hashes and coverage."""
    string_matrix(
        context.inputs["aliases"],
        context.inputs["links"],
        context.inputs["catalog"],
        PerturbationSplitOrder.model_validate_json(
            context.inputs["partitions"].read_bytes()
        ),
        context.outputs["graph"].parent,
    )
