"""Reject incomplete or modified reference fits when resuming a search."""

import json
from pathlib import Path

import pytest

from rico.research.architecture_sweep.io import sha
from rico.research.response_objective.control_reuse import reuse_control


def test_control_reuse_requires_matching_hashes_and_complete_history(tmp_path: Path):
    """Copied controls retain identity; corrupted or truncated records cannot pass."""
    source = tmp_path / "123"
    folder = source / "control/123457"
    folder.mkdir(parents=True)
    candidate = {"name": "control", "settings": {"epochs": 2}}
    weights = {"donor_kl": 1.0}
    (source / "protocol.json").write_text(
        json.dumps(
            {
                "candidates": [candidate],
                "dataset_sha256": "data",
                "source_commit": "code",
            }
        )
    )
    (folder / "checkpoint.pt").write_bytes(b"weights")
    (folder / "predictions.npz").write_bytes(b"predictions")
    (folder / "epochs.jsonl").write_text(
        "".join(json.dumps({"epoch": i}) + "\n" for i in range(3))
    )
    row = {"seed": 123457, "arm": "control", "loss_weights": weights}
    for name, field in (
        ("checkpoint.pt", "checkpoint_sha256"),
        ("predictions.npz", "predictions_sha256"),
        ("epochs.jsonl", "epochs_sha256"),
    ):
        row[field] = sha(folder / name)
    (folder / "complete.json").write_text(json.dumps(row))
    result = reuse_control(source, tmp_path / "out", 123457, candidate, weights, "data")
    assert result["reused_from_run"] == "123"
    (folder / "predictions.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        reuse_control(source, tmp_path / "out2", 123457, candidate, weights, "data")
    (folder / "predictions.npz").write_bytes(b"predictions")
    (folder / "epochs.jsonl").write_text('{"epoch": 0}\n')
    row["epochs_sha256"] = sha(folder / "epochs.jsonl")
    (folder / "complete.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="incomplete"):
        reuse_control(source, tmp_path / "out3", 123457, candidate, weights, "data")
