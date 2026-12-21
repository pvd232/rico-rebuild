"""Bind model plans to completed original-source reconstruction artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter
from viper.artifact_values import Artifact, ArtifactPointer
from viper.artifacts import artifact
from viper.roles import DataRole

from rico.files import write_json_atomic

type References = dict[str, ArtifactPointer]
_REFERENCE_MAP = TypeAdapter(References)


def read_references(path: Path) -> References:
    """Read which VIPER run, stage and output supplied each named model input.

    The JSON identifies the outputs. resolve_inputs asks VIPER to verify each
    producer and determine whether the output belongs to training or evaluation.
    """
    pointers = _REFERENCE_MAP.validate_json(path.read_bytes())
    # The input name changed. The producer's original VIPER pointer stays intact.
    if "ppi112" in pointers:
        if "interaction_features" in pointers:
            raise ValueError("Two inputs specify MIL interaction features")
        pointers["interaction_features"] = pointers.pop("ppi112")
    return pointers


def write_references(path: Path, values: Mapping[str, ArtifactPointer]) -> None:
    """Publish the complete input list after every pointer has been serialized.

    Several stages produce an output named split. Saving the run and stage
    with each output keeps the training split distinct from the HOLD split.
    """
    write_json_atomic(
        path, {name: pin.model_dump(mode="json") for name, pin in values.items()}
    )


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
        "family": "family.pt",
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
    pointers = read_references(path)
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
