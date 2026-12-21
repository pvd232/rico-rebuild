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
        context.input_file("aliases"),
        context.input_file("links"),
        context.input_file("catalog"),
        PerturbationSplitOrder.model_validate_json(
            context.input_file("partitions").read_bytes()
        ),
        context.outputs["graph"],
        context.outputs["metadata"],
    )
