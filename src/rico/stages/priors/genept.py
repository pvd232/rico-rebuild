"""Persist the GenePT projection from the original source download."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import save_tensor_file
from rico.priors.genept import fit_genept_identity


@build(config=BuildConfig)
def genept_identity(context: StageContext[BuildConfig]) -> None:
    """Fit the text prior on covered FIT genes and retain its PCA operator."""
    result = fit_genept_identity(
        context.input_file("source"),
        context.input_file("catalog"),
        PerturbationSplitOrder.model_validate_json(
            context.input_file("partitions").read_bytes()
        ),
        device="cuda",
    )
    save_tensor_file(context.outputs["identity"], result)
