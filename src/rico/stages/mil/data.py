"""Declared MIL data boundary."""

from __future__ import annotations

import numpy as np
from viper.config import BuildConfig
from viper.stages import StageContext, build


@build(config=BuildConfig)
def publish_evaluation_data(context: StageContext[BuildConfig]) -> None:
    with np.load(context.inputs["source"], allow_pickle=False) as truth:
        np.savez_compressed(
            context.outputs["split"],
            perts=truth["perts"].astype(str),
            rows=np.arange(len(truth["perts"]), dtype=np.int64),
        )
    context.outputs["truth"].write_bytes(context.inputs["source"].read_bytes())
