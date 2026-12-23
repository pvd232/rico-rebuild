"""Load the registered G release and verify every production input by digest."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from rico.domain.mil.g_checkpoint import predict_g
from rico.domain.mil.serialization import file_sha256

POINTER = Path("models/direct_mil.json")
INPUTS = ("checkpoint", "manifest", "response_data", "annotations", "reliability")


def release(root: Path) -> dict[str, Any]:
    """Resolve one production selection, including its exact checkpoint and epoch."""
    record = json.loads((root / POINTER).read_bytes())
    spec = json.loads((root / record["model_inputs"]).read_bytes())
    if (
        record["trial"] != "G"
        or record["model_id"] != spec["model_id"]
        or record["canonical_seed"] != spec["seed"]
        or record["selected_pass"] != spec["epoch"]
        or record["selected_checkpoint"] != spec["files"]["checkpoint"]
    ):
        raise ValueError("The G checkpoint and production input catalogue differ")
    return spec


def local_file(root: Path, entry: dict[str, Any], *, fetch: bool = False) -> Path:
    """Accept only pinned local bytes; publish a verified download atomically."""
    path = (root / entry["path"]).resolve()
    if not path.is_relative_to((root / "inputs").resolve()):
        raise ValueError("Registered model assets must be under inputs/")
    if fetch and not path.exists():
        uri = entry["remote_path"]
        if not uri.startswith("gs://") or not uri.endswith("/" + entry["sha256"]):
            raise ValueError("Expected a content-addressed Cloud Storage object")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            tmp = Path(directory) / "payload"
            subprocess.run(
                ["gcloud", "storage", "cp", "--quiet", uri, str(tmp)], check=True
            )
            check_file(tmp, entry)
            tmp.replace(path)
    else:
        check_file(path, entry)
    return path


def check_file(path: Path, entry: dict[str, Any]) -> None:
    """Reject truncated, absent or substituted artifacts before deserialization."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}; run model_pipeline fetch with GCS access"
        )
    if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
        raise ValueError(f"G release file differs: {path.name}")


def fetch_release(root: Path, *, reference: bool = False) -> None:
    """Materialize the selected model; reference predictions are optional smoke inputs."""
    spec = release(root)
    for name in (*INPUTS, *(("reference",) if reference else ())):
        local_file(root, spec["files"][name], fetch=True)


def arrays(root: Path, split: str) -> dict[str, np.ndarray]:
    """Run the selected frozen G student on a named split, without labels."""
    spec = release(root)
    files = {name: local_file(root, spec["files"][name]) for name in INPUTS}
    values = predict_g(files, split)
    values["checkpoint_sha256"] = np.asarray(spec["files"]["checkpoint"]["sha256"])
    values["split"] = np.asarray(split)
    return values


def predict_registered(root: Path, output: Path, split: str) -> Path:
    """Use the existing model_pipeline prediction schema for the registered model."""
    if output.exists():
        raise FileExistsError(output)
    values = arrays(root, split)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(
            stream,
            prediction=values["prediction"],
            perts=values["perts"],
            genes=values["genes"],
            split=values["split"],
            checkpoint_sha256=values["checkpoint_sha256"],
        )
    return output


def smoke_registered(root: Path) -> dict[str, Any]:
    """Require exact equality with both original prediction arrays on the reference GPU."""
    spec = release(root)
    path = local_file(root, spec["files"]["reference"])
    with np.load(path, allow_pickle=False) as reference:
        for split in ("tune", "hold"):
            actual = arrays(root, split)
            np.testing.assert_array_equal(actual["perts"], reference[split + "_names"])
            np.testing.assert_array_equal(actual["prediction"], reference[split])
    return {
        "seed": spec["seed"],
        "epoch": spec["epoch"],
        "exact_tune": True,
        "exact_hold": True,
    }
