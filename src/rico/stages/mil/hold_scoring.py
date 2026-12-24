"""Independent CPU scoring of frozen unlabeled HOLD predictions."""

from __future__ import annotations

import json

import numpy as np
from viper.artifact_values import Readable
from viper.config import DiagnosticConfig
from viper.metrics import metric
from viper.stages import StageContext, diagnostic

from rico.metrics.pearson import pearson_delta_torch


@metric(metric_id="p7_hold_pearson_delta")
def hold_pearson(predictions: Readable, truth: Readable, split: Readable) -> float:
    """Check axes and score the selected prediction on the separately held outcomes."""
    with (
        predictions.open() as p,
        truth.open() as t,
        split.open() as s,
        np.load(p, allow_pickle=False) as pred,
        np.load(t, allow_pickle=False) as measured,
        np.load(s, allow_pickle=False) as selection,
    ):
        if str(pred["split"]) != "hold":
            raise ValueError("Expected frozen HOLD predictions")
        rows = selection["rows"]
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or np.any((rows < 0) | (rows >= len(pred["perts"])))
            or len(np.unique(rows)) != len(rows)
        ):
            raise ValueError("Invalid HOLD scoring membership")
        labels = pred["perts"][rows].astype(str)
        np.testing.assert_array_equal(labels, selection["perts"].astype(str))
        np.testing.assert_array_equal(labels, measured["perts"].astype(str))
        for name in ("genes", "response_gene_ids"):
            if name in measured:
                np.testing.assert_array_equal(
                    pred["genes"].astype(str), measured[name].astype(str)
                )
        return pearson_delta_torch(
            pred["prediction"][rows], measured["historical"], device="cpu"
        )


@diagnostic(config=DiagnosticConfig)
def score_hold_predictions(context: StageContext[DiagnosticConfig]) -> None:
    """Persist only the overall actual HOLD number, not protected target values."""
    value = hold_pearson(
        context.input_file("predictions"),
        context.input_file("truth"),
        context.input_file("split"),
    )
    context.outputs["score"].write_text(
        json.dumps(
            {"hold_pearson_delta": value, "split": "hold", "prediction_frozen": True},
            indent=2,
        )
        + "\n"
    )
