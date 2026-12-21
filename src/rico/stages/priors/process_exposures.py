"""Persist direct MIL process exposures with their original-source identities."""

from __future__ import annotations

import json

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.control_programs import write_deterministic_npz
from rico.domain.control_state import PerturbationSplitOrder
from rico.priors.process_exposures import build_process_exposures


@build(config=BuildConfig)
def process_exposures(context: StageContext[BuildConfig]) -> None:
    """Record each gene’s process memberships and the process groups supported by FIT genes."""
    partitions = PerturbationSplitOrder.model_validate_json(
        context.input_file("partitions").read_bytes()
    )
    arrays, metadata = build_process_exposures(
        {name: context.input_file(name) for name in context.inputs}, partitions
    )
    write_deterministic_npz(context.outputs["graph"], **arrays)
    context.outputs["metadata"].write_text(json.dumps(metadata, indent=2) + "\n")
