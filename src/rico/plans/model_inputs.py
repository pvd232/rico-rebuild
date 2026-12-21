"""Bind model plans to completed original-source reconstruction artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter
from viper.artifact_values import Artifact, ArtifactPointer
from viper.artifacts import artifact
from viper.roles import DataRole

ModelName = Literal["mil", "hopfield"]

DATASET_FILES: dict[ModelName, dict[str, str]] = {
    "mil": {
        "response_data": "response_data.pt",
        "dependency": "dependency.pt",
        "cell_pool": "cell_pool.pt",
        "manifest": "manifest.json",
        "tune_truth": "tune_truth.npz",
        "catalog": "gene_catalog.json",
    },
    "hopfield": {
        "responses": "responses.pt",
        "queries": "queries.pt",
        "validation": "validation.pt",
        "family": "family64.pt",
        "split": "splits.json",
        "catalog": "gene_catalog.json",
    },
}


def resolve_inputs(
    path: Path, *, root: Path, expected: set[str] | None = None
) -> dict[str, Artifact]:
    """Resolve each output through its pinned VIPER run and stage identity.

    The file stores only pointers. VIPER obtains the role from the producer
    and verifies the saved run before binding the selected output.
    """
    pointers = TypeAdapter(dict[str, ArtifactPointer]).validate_json(path.read_bytes())
    if expected is not None and set(pointers) != expected:
        raise ValueError("Artifact names differ from the required dataset files")
    return {name: artifact(pointer, root=root) for name, pointer in pointers.items()}


def load_model_inputs(
    path: Path, model: ModelName, *, root: Path | None = None, prepared: bool = False
) -> dict[str, Artifact]:
    """Separate model inputs from the split and truth used for confirmation."""
    if prepared and model != "hopfield":
        raise ValueError("Only Hopfield accepts precomputed keys and calibration")
    names = (
        {"fit_data", "queries", "validation", "keys", "teacher", "calibration"}
        if prepared
        else set(DATASET_FILES[model])
    )
    inputs = resolve_inputs(
        path,
        root=root if root is not None else Path.cwd(),
        expected=names | {"benchmark_split", "benchmark_truth"},
    )
    for name, value in inputs.items():
        role = DataRole.TUNE if name in names else DataRole.BENCHMARK
        if value.data_role != role:
            raise ValueError(f"{model} artifact role differs: {name}")
    return inputs
