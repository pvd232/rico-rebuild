"""Summarize the user-capped intermediate sprint without architecture selection."""
import argparse
import json
from pathlib import Path
import numpy as np

ARM_NAMES = {
    "A0": "Matched response-context control",
    "A1": "Correct direct programs, rank 128",
    "A2": "Rewired direct programs, rank 128",
    "A3": "Correct direct programs, rank 64",
    "A4": "Correct direct programs, rank 256",
    "A5": "Program map restricted to response span",
    "A6": "Correct propagated programs, depth 12",
    "A7": "Rewired propagated programs, depth 12",
    "A8": "Eight program fields",
    "A9": "Hierarchical process readout",
    "A10": "Gene conditioner with zero regulatory features",
    "A11": "Gene conditioner with correct AG/TF features",
    "A12": "Gene conditioner with shuffled AG/TF features",
}
CONTRASTS = [
    ("process_value", {"A1": 1, "A0": -1}),
    ("membership_specificity", {"A1": 1, "A2": -1}),
    ("rank64", {"A3": 1, "A1": -1}),
    ("rank256", {"A4": 1, "A1": -1}),
    ("shared_expression_span", {"A5": 1, "A1": -1}),
    ("propagation", {"A6": 1, "A1": -1}),
    ("propagation_specificity_increment", {"A6": 1, "A7": -1, "A1": -1, "A2": 1}),
    ("eight_fields", {"A8": 1, "A1": -1}),
    ("hierarchical_readout", {"A9": 1, "A1": -1}),
    ("conditioner_capacity", {"A10": 1, "A1": -1}),
    ("regulatory_evidence", {"A11": 1, "A10": -1}),
    ("regulatory_assignments", {"A11": 1, "A12": -1}),
]


def summarize(out):
    folder = out / "s123460"
    progress = json.loads((out / "resident_progress.json").read_text())
    assert progress["status"] == "target_complete" and progress["target_pass"] == 8
    rows, arrays, streams, new_training = [], {}, {}, 0.
    for arm, name in ARM_NAMES.items():
        record = json.loads((folder / arm / "training.json").read_text())
        assert record["epoch"] == 8 and record["seed"] == 123460
        h = next(h for h in record["history"] if h["epoch"] == 8)
        with np.load(folder / arm / "epoch8.npz") as data:
            np.testing.assert_array_equal(data["tune_rows"], np.arange(82))
            arrays[arm] = data["tune_pd"].copy()
            assert abs(float(arrays[arm].mean())-h["scores"]["tune_PD"]) < 1e-10
        for item in record["history"]:
            streams.setdefault(item["epoch"], set()).add(item["stream_sha256"])
            if item["epoch"] > (8 if arm == "A0" else 6):
                new_training += item["training_seconds"]
        rows.append(dict(arm=arm, name=name, pass_number=8, **h["scores"],
                         checkpoint_sha256=record["checkpoint_sha256"],
                         training_seconds=sum(x["training_seconds"] for x in record["history"])))
    assert len(streams) == 8 and all(len(v) == 1 for v in streams.values())
    index = np.random.default_rng(20261001).integers(0,82,size=(5000,82))
    contrasts = []
    for name, weights in CONTRASTS:
        delta = sum(arrays[arm]*weight for arm, weight in weights.items())
        means = delta[index].mean(1)
        contrasts.append(dict(name=name, weights=weights, mean=float(delta.mean()),
                              paired_95_percent_CI=np.quantile(means,[.025,.975]).tolist()))
    result = dict(status="intermediate_pass8_complete", scientific_endpoint_pass=16,
        winner_selected=False, HOLD_outcome_access=False, seed=123460,
        rows=rows, contrasts=contrasts,
        uncertainty="Descriptive paired identity bootstrap, 5000 draws, seed 20261001; pointwise intervals without multiplicity correction.",
        execution=dict(environment_loads=progress["environment_loads"],
                       resumed_existing_passes=80, newly_completed_passes=24,
                       worker_seconds=progress["elapsed_seconds"],
                       useful_training_seconds=new_training,
                       non_training_seconds=progress["elapsed_seconds"]-new_training,
                       checkpoint_replays=progress["checkpoint_replays"],
                       source_hash=progress["science_code_hash"],
                       driver_hash=progress["driver_sha256"],
                       matched_stream_hashes=True, run_id=progress["run_id"]))
    path = out / "sprint_summary.json"
    path.write_text(json.dumps(result, indent=2)+"\n")
    print("SPRINT_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    summarize(p.parse_args().out)
