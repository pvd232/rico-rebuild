"""Recover complete reference fits after an interrupted validation search."""

import json
import shutil
from pathlib import Path
from typing import Any

from rico.research.architecture_sweep.io import read, sha


def reuse_control(
    source: Path,
    out: Path,
    seed: int,
    candidate: dict[str, Any],
    weights: dict[str, float],
    dataset_sha: str,
) -> dict[str, Any]:
    """Copy only authenticated complete control fits; caller verifies prediction parity."""
    protocol = read(source / "protocol.json")
    if (
        candidate["name"] != "control"
        or protocol["candidates"][0] != candidate
        or protocol["dataset_sha256"] != dataset_sha
    ):
        raise ValueError("Reused control specification differs")
    folder = source / "control" / str(seed)
    row = read(folder / "complete.json")
    if row["seed"] != seed or row["arm"] != "control" or row["loss_weights"] != weights:
        raise ValueError("Reused control identity or objective differs")
    for name, field in (
        ("checkpoint.pt", "checkpoint_sha256"),
        ("predictions.npz", "predictions_sha256"),
        ("epochs.jsonl", "epochs_sha256"),
    ):
        if sha(folder / name) != row[field]:
            raise ValueError("Reused artifact hash mismatch: " + name)
    with (folder / "epochs.jsonl").open() as stream:
        epochs = [json.loads(line)["epoch"] for line in stream]
    if epochs != list(range(candidate["settings"]["epochs"] + 1)):
        raise ValueError("Reused trajectory is incomplete")
    shutil.copytree(folder, out / "control" / str(seed))
    return {
        **row,
        "reused_from_run": source.name,
        "reused_source_commit": protocol["source_commit"],
    }
