"""Bind model plans to completed original-source reconstruction artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter
from viper.benchmark import RunArtifactDraft

ModelName = Literal["mil", "hopfield"]

DATASET_FILES: dict[ModelName, dict[str, str]] = {
    "mil": {
        "response_data": "response_data.pt",
        "dependency": "dependency.pt",
        "cell_pool": "cell_pool.pt",
        "manifest": "manifest.json",
        "tune_truth": "tune_truth.npz",
        "catalog": "gene_catalog.json",
        "memberships": "memberships.npz",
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


def load_model_inputs(path: Path, model: ModelName) -> dict[str, RunArtifactDraft]:
    """Require complete reconstruction references and keep benchmark truth separate."""
    inputs = TypeAdapter(dict[str, RunArtifactDraft]).validate_json(path.read_bytes())
    expected = set(DATASET_FILES[model]) | {"benchmark_split", "benchmark_truth"}
    if set(inputs) != expected:
        raise ValueError(
            f"{model} artifact names differ from its required dataset files"
        )
    for name, value in inputs.items():
        role = "validation" if name in DATASET_FILES[model] else "benchmark"
        if value.data_role != role:
            raise ValueError(f"{model} artifact role differs: {name}")
    return inputs
