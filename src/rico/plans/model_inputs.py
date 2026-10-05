"""Acquire released model datasets through immutable native Viper downloads.

These downloads identify prepared dataset bytes. Preparation from the original
biological providers remains outside this dataset boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter
from viper.authoring import StageDraft, download
from viper.http import HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import StageOutputs

from rico.plans.mil import artifact

ModelName = Literal["mil", "hopfield"]
DataRole = Literal["training", "validation", "benchmark"]

DATASET_FILES: dict[ModelName, dict[str, tuple[str, DataRole]]] = {
    "mil": {
        "response_data": ("response_data.pt", "training"),
        "dependency": ("dependency.pt", "validation"),
        "cell_pool": ("cell_pool.pt", "training"),
        "manifest": ("manifest.json", "training"),
        "tune_truth": ("tune_truth.npz", "validation"),
        "catalog": ("gene_catalog.json", "training"),
        "memberships": ("memberships.npz", "training"),
        "hold_truth": ("hold_truth.npz", "benchmark"),
    },
    "hopfield": {
        "responses": ("responses.pt", "validation"),
        "queries": ("queries.pt", "validation"),
        "validation": ("validation.pt", "validation"),
        "family": ("family64.pt", "validation"),
        "split": ("splits.json", "validation"),
        "catalog": ("gene_catalog.json", "validation"),
        "hold_truth": ("hold_truth.npz", "benchmark"),
    },
}


def load_model_sources(path: Path, model: ModelName) -> dict[str, HttpRequestSpec]:
    """Read byte-pinned HTTP requests for exactly one model's dataset files."""
    requests = TypeAdapter(dict[str, HttpRequestSpec]).validate_json(path.read_bytes())
    if set(requests) != set(DATASET_FILES[model]):
        raise ValueError(f"{model} source names differ from its required dataset files")
    return requests


def declare_model_downloads(
    model: ModelName, requests: Mapping[str, HttpRequestSpec]
) -> tuple[StageDraft, ...]:
    """Give each file its own download stage and independently reusable receipt."""
    if set(requests) != set(DATASET_FILES[model]):
        raise ValueError(f"{model} source names differ from its required dataset files")
    stages = []
    for name, (filename, role) in DATASET_FILES[model].items():
        request = requests[name]
        host = request.url.host
        if host is None:
            raise ValueError(f"{model}/{name} request has no HTTP host")
        scheme: Literal["http", "https"] = (
            "https" if request.url.scheme == "https" else "http"
        )
        stages.append(
            download(
                stage_id=f"download_{model}_{name}",
                inputs={"source": request},
                outputs=StageOutputs(
                    source=artifact(f"inputs/{model}/{filename}", role)
                ),
                policy=HttpRetrievalPolicy(
                    allowed_schemes=frozenset({scheme}),
                    allowed_hosts=frozenset({host}),
                    allowed_ports=frozenset(
                        {request.url.port or (443 if scheme == "https" else 80)}
                    ),
                    max_redirects=0,
                    max_body_bytes=request.expected_body_bytes,
                    timeout_seconds=21_600,
                ),
            )
        )
    return tuple(stages)
