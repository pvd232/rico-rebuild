"""Check both final inference adapters against frozen prediction arrays."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from viper.config import MetricConfig
from viper.metrics import MetricContext

from rico.domain.shared_program.serialization import seed_all
from rico.metrics.pearson_delta import pearson_delta
from rico.stages.hopfield.config import HopfieldEvalConfig
from rico.stages.hopfield.inference import evaluate_hopfield
from rico.stages.shared_program import ResponseEvalConfig
from rico.stages.shared_program.evaluation import evaluate_response

seed_all(123464)
out = Path("archive/reports/viper_components")
receipt = {}
base = Path("/home/machina/rico-gene-supervision/inputs/family64_no_corum_all")
gate = out / "mil_gate"
with np.load(base / "hold_truth.npz") as z:
    np.savez_compressed(
        gate / "hold_split.npz",
        perts=z["perts"],
        rows=np.arange(len(z["perts"]), dtype=np.int64),
    )
ctx = SimpleNamespace(
    config=ResponseEvalConfig(),
    inputs=dict(
        manifest=gate / "manifest.json",
        response_data=base / "response_data.pt",
        model=gate / "model.pt",
        test=gate / "hold_split.npz",
        scoring_truth=base / "hold_truth.npz",
    ),
    outputs=dict(predictions=gate / "hold_predictions.npz"),
)
evaluate_response(ctx)
ref = Path(
    "/home/machina/rico-gene-supervision/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/family64_no_corum_all_20261004_s123464/hold_predictions.npz"
)
with np.load(gate / "hold_predictions.npz") as actual, np.load(ref) as expected:
    key = "prediction" if "prediction" in expected else "predictions"
    assert np.array_equal(actual["prediction"], expected[key])
    receipt["MIL"] = dict(
        max_prediction_error=0.0,
        hold_pearson_delta=pearson_delta(
            MetricContext(config=MetricConfig()),
            predictions=actual["prediction"],
            targets=actual["target"],
        ),
    )
hop = json.loads((out / "hopfield_gate.json").read_text())
run = Path(hop["run"]).parent / "artifacts"
with np.load("inputs/hopfield/expanded/test_truth.npz") as z:
    np.savez_compressed(
        "inputs/hopfield/expanded/hold_truth.npz",
        perts=z["ids"],
        historical=z["truth"],
        genes=z["genes"],
    )
    np.savez_compressed(
        out / "hopfield_hold_split.npz",
        perts=z["ids"],
        rows=np.arange(len(z["ids"]), dtype=np.int64),
    )
ctx = SimpleNamespace(
    config=HopfieldEvalConfig(),
    inputs=dict(
        model=run / "train_hopfield/model/model.pt",
        memory=run / "donor_memory/memory/memory.pt",
        encoded_queries=run / "encode_queries/encoded_queries/queries.pt",
        test=out / "hopfield_hold_split.npz",
        scoring_truth=Path("inputs/hopfield/expanded/hold_truth.npz"),
    ),
    outputs=dict(predictions=out / "hopfield_hold_predictions.npz"),
)
evaluate_hopfield(ctx)
with (
    np.load(out / "hopfield_hold_predictions.npz") as actual,
    np.load("inputs/hopfield/expanded/predictions.npz") as expected,
):
    assert np.array_equal(actual["prediction"], expected["hold"])
    receipt["Hopfield"] = dict(
        max_prediction_error=0.0,
        hold_pearson_delta=pearson_delta(
            MetricContext(config=MetricConfig()),
            predictions=actual["prediction"],
            targets=actual["target"],
        ),
    )
(out / "inference_gate.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt), flush=True)
