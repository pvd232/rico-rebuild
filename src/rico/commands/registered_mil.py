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


def release(root: Path, seed: int | None = None) -> dict[str, Any]:
    """Resolve one production selection, including its exact checkpoint and epoch."""
    record = json.loads((root / POINTER).read_bytes())
    catalogue = json.loads((root / record["model_inputs"]).read_bytes())
    chosen = record["canonical_seed"] if seed is None else seed
    if str(chosen) not in catalogue["replicas"]:
        raise ValueError(f"Unknown G seed: {chosen}")
    spec = catalogue["replicas"][str(chosen)]
    entry = next((r for r in record["seeds"] if r["canonical_seed"] == chosen), None)
    if (
        entry is None
        or record["trial"] != "G"
        or record["model_id"] != spec["model_id"]
        or chosen != spec["seed"]
        or record["selected_pass"] != spec["epoch"]
        or entry["selected_checkpoint"] != spec["files"]["checkpoint"]
        or entry["reference_predictions"] != spec["files"]["reference"]
        or (
            chosen == record["canonical_seed"]
            and (
                record["selected_checkpoint"] != entry["selected_checkpoint"]
                or record["reference_predictions"] != entry["reference_predictions"]
            )
        )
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
    """Materialize each replica and optionally its smoke-test predictions."""
    seen = set()
    for entry in json.loads((root / POINTER).read_bytes())["seeds"]:
        spec = release(root, entry["canonical_seed"])
        for name in (*INPUTS, *(("reference",) if reference else ())):
            item = spec["files"][name]
            key = (item["path"], item["sha256"])
            if key not in seen:
                local_file(root, item, fetch=True)
                seen.add(key)


def arrays(root: Path, split: str, seed: int | None = None) -> dict[str, np.ndarray]:
    """Run the selected frozen G student on a named split, without labels."""
    spec = release(root, seed)
    files = {name: local_file(root, spec["files"][name]) for name in INPUTS}
    values = predict_g(files, split, seed=spec["seed"], epoch=spec["epoch"])
    values["checkpoint_sha256"] = np.asarray(spec["files"]["checkpoint"]["sha256"])
    values["split"] = np.asarray(split)
    return values


def predict_registered(
    root: Path, output: Path, split: str, seed: int | None = None
) -> Path:
    """Use the existing model_pipeline prediction schema for the registered model."""
    if output.exists():
        raise FileExistsError(output)
    values = arrays(root, split, seed)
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


def smoke_registered(root: Path, seed: int) -> dict[str, Any]:
    """Require exact equality with the saved adjusted predictions on both splits."""
    spec = release(root, seed)
    path = local_file(root, spec["files"]["reference"])
    splits = {}
    with np.load(path, allow_pickle=False) as reference:
        for split in ("tune", "hold"):
            actual = arrays(root, split, seed)
            np.testing.assert_array_equal(actual["perts"], reference[split + "_names"])
            np.testing.assert_array_equal(actual["prediction"], reference[split])
            splits[split] = {
                "shape": list(actual["prediction"].shape),
                "exact": True,
                "max_abs_error": 0.0,
            }
    return {
        "seed": spec["seed"],
        "epoch": spec["epoch"],
        "checkpoint_sha256": spec["files"]["checkpoint"]["sha256"],
        "reference_sha256": spec["files"]["reference"]["sha256"],
        "exact_tune": True,
        "exact_hold": True,
        "splits": splits,
    }
