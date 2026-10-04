"""Compare a completed refactor run against its pinned, trusted predecessor.

This is an offline verification tool, not a stage or a training dependency.
The older reference checkpoint is deserialized only after its expected hash
has been checked. New checkpoints always use the data-only loader.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from rico.domain.shared_program.serialization import file_sha256, state_sha256
from rico.eval.metrics import pearson_delta_torch


def verify(run, reference_run, expected_reference_sha, output):
    reference_model = (
        reference_run / "archive/exports/train_frozen128/model/training/model.pt"
    )
    if file_sha256(reference_model) != expected_reference_sha:
        raise ValueError(
            "Reference checkpoint differs from the pinned trusted artifact"
        )
    old = torch.load(reference_model, map_location="cpu", weights_only=False)
    current_model = run / "archive/exports/train_shared_program/model/training/model.pt"
    new = torch.load(current_model, map_location="cpu", weights_only=True)
    old_report = json.loads(
        (
            reference_run
            / "archive/exports/train_frozen128/training_record/training/training.json"
        ).read_text()
    )
    new_report = json.loads(
        (
            run
            / "archive/exports/train_shared_program/training_record/training/training.json"
        ).read_text()
    )
    with np.load(
        reference_run
        / "archive/exports/evaluate_frozen128/predictions/evaluation/predictions.npz"
    ) as z:
        reference_prediction, reference_truth = z["prediction"], z["target"]
    with np.load(
        run / "archive/exports/evaluate_response/predictions/evaluation/predictions.npz"
    ) as z:
        prediction, truth = z["prediction"], z["target"]
    report = dict(
        reference_checkpoint_sha256=expected_reference_sha,
        new_checkpoint_sha256=file_sha256(current_model),
        state_dict_identical=set(old["model"]) == set(new["model"])
        and all(torch.equal(old["model"][k], new["model"][k]) for k in old["model"]),
        reference_state_sha256=state_sha256(old["model"].items()),
        new_state_sha256=state_sha256(new["model"].items()),
        dependency_tensors_identical={
            k: torch.equal(old["dependency"][k], new["dependency"][k])
            for k in ("basis", "family", "memory", "keys")
        },
        predictions_identical=np.array_equal(reference_prediction, prediction),
        targets_identical=np.array_equal(reference_truth, truth),
        prediction_max_absolute_error=float(
            np.abs(reference_prediction - prediction).max()
        ),
        teacher_history_identical=old_report["teacher_history"]
        == new_report["teacher_history"],
        predictor_losses_identical=[
            a["losses"] == b["losses"]
            for a, b in zip(old_report["history"], new_report["history"], strict=True)
        ],
        batch_and_hiding_streams_identical=[
            a["stream_sha256"] == b["stream_sha256"]
            for a, b in zip(old_report["history"], new_report["history"], strict=True)
        ],
        old_selected_epoch=old["epoch"],
        new_selected_epoch=new["epoch"],
        canonical_reference_pearson_delta=pearson_delta_torch(
            reference_prediction, reference_truth
        ),
        canonical_new_pearson_delta=pearson_delta_torch(prediction, truth),
        selection=new_report["selection"],
        experiment_modules_imported=sorted(
            n for n in sys.modules if n.startswith("rico.experiments")
        ),
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    assert (
        report["state_dict_identical"]
        and report["predictions_identical"]
        and report["targets_identical"]
    )
    assert report["teacher_history_identical"] and all(
        report["predictor_losses_identical"]
    )
    assert all(report["dependency_tensors_identical"].values()) and all(
        report["batch_and_hiding_streams_identical"]
    )
    assert not report["experiment_modules_imported"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--reference-run", type=Path, required=True)
    p.add_argument("--reference-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    verify(a.run, a.reference_run, a.reference_sha256, a.out)


if __name__ == "__main__":
    main()
