"""Persist the MIL interaction prior before model-input assembly."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import save_tensor_file
from rico.priors.mil_identity import fit_interaction_identity


@build(config=BuildConfig)
def interaction_identity(context: StageContext[BuildConfig]) -> None:
    """Fit the adopted 112-column PPI tail using only the FIT gene partition."""
    result = fit_interaction_identity(
        context.inputs["interactions"],
        context.inputs["catalog"],
        PerturbationSplitOrder.model_validate_json(
            context.inputs["partitions"].read_bytes()
        ),
        device="cuda",
    )
    save_tensor_file(context.outputs["identity"], result)
