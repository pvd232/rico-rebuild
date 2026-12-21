"""Declared MIL data boundary."""

from __future__ import annotations

import numpy as np
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.files import open_binary


@build(config=BuildConfig)
def publish_evaluation_data(context: StageContext[BuildConfig]) -> None:
    with (
        open_binary(context.input_file("source")) as stream,
        np.load(stream, allow_pickle=False) as truth,
    ):
        np.savez_compressed(
            context.outputs["split"],
            perts=truth["perts"].astype(str),
            rows=np.arange(len(truth["perts"]), dtype=np.int64),
        )
    context.outputs["truth"].write_bytes(context.input_file("source").read_bytes())
