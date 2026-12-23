"""Rescore saved Hopfield predictions for the global and matched control comparisons."""

from __future__ import annotations

import json

import numpy as np
from viper.config import DiagnosticConfig
from viper.stages import StageContext, diagnostic

from rico.metrics.pearson_delta import pearson_delta


@diagnostic(config=DiagnosticConfig)
def replay_pearson(context: StageContext[DiagnosticConfig]) -> None:
    """Record one TUNE score for each control method and training seed.

    Each archive pairs predicted and measured expression changes for 82
    validation perturbations across 5,000 genes. Both training methods use
    the same evaluation reference, the mean expression of all eligible
    control cells. Require identical measured changes across all six files.

    Reject unexpected dimensions and nonfinite values. Write the mean
    Pearson correlation for each method and seed to the scores output.
    """
    if len(context.inputs) != 6:
        raise ValueError("Expected two control references and three seeds")
    reference = None
    scores = {}
    for name in sorted(context.inputs):
        # Each archive contains predictions and the common global-control target.
        with (
            context.input_file(name).open() as stream,
            np.load(stream, allow_pickle=False) as data,
        ):
            prediction, target = data["prediction"], data["target"]

        if prediction.shape != (82, 5000) or target.shape != prediction.shape:
            raise ValueError(f"{name} has unexpected TUNE axes")
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError(f"{name} contains nonfinite values")
        if reference is None:
            reference = target
        elif not np.array_equal(reference, target):
            raise ValueError(f"{name} uses a different target or row order")

        result = context.evaluate(pearson_delta, prediction, target)
        scores[name] = result.value

    context.outputs["scores"].write_text(json.dumps(scores, allow_nan=False))
