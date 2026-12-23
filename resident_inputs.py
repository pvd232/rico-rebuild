"""Ingress for the hash-pinned P7 inputs and static CUDA packing limits."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor
from torch.utils._pytree import tree_map

from rico.domain.mil.inputs import PreparedResponseData
from rico.domain.mil.tensors import DependencyState, PreparedResponsePayload

PROCESS_DIGEST = "14028f23578705c9058b37381c24b96993e2df25902d628ce467946dec7de3d3"


def readback(path: Path, expected: str) -> None:
    """Bind each staged file to the declared SHA-256 before deserialization."""
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"P7 input digest differs: {path.name}")


def all_schedule(offsets: Tensor) -> tuple[tuple[int, int], ...]:
    """Compute the reference full-cell packing schedule from ingress metadata."""
    if offsets.device.type != "cpu":
        raise ValueError("Cell offsets must be inspected before CUDA upload")
    start = width = 0
    result = []
    for row, count in enumerate(offsets.diff().tolist()):
        widest = max(width, count)
        if row > start and (row + 1 - start) * widest * widest > 4_000_000:
            result.append((row, width))
            start, width = row, count
        else:
            width = widest
    return (*result, (len(offsets) - 1, width))


def capacity(pointer: Tensor, batch_size: int = 64) -> int:
    """Bound a pack using the largest possible set of distinct query neighborhoods."""
    if pointer.device.type != "cpu":
        raise ValueError("Graph capacity must be computed before CUDA upload")
    lengths = pointer.diff()
    return max(1, int(lengths.topk(min(batch_size, len(lengths))).values.sum()))


@dataclass(frozen=True)
class P7Inputs:
    data: PreparedResponseData
    state: DependencyState
    cells: Tensor
    offsets: Tensor
    farthest: Tensor
    bank_schedule: tuple[tuple[int, int], ...]
    graph_capacity: tuple[int, int, int, int]
    annotations: Tensor
    reliability: Tensor


def load_p7(
    work: Path, process_path: Path, reliability_path: Path, device: torch.device,
) -> P7Inputs:
    """Read FIT-only assets and upload tensors once; keep graph metadata at ingress."""
    if device.type != "cuda":
        raise ValueError("P7 inputs require CUDA")
    root = work / "sensitivity/independent"
    manifest = json.loads((root / "manifest.json").read_bytes())

    def upload(value: object) -> object:
        return value.to(device=device) if isinstance(value, Tensor) else value

    response = root / "response_data.pt"
    dependency = root / "dependency.pt"
    cell_pool = root / "cell_pool.pt"
    for path in (response, dependency, cell_pool):
        readback(path, manifest["files"][path.stem]["sha256"])
    readback(process_path, PROCESS_DIGEST)
    payload = torch.load(response, mmap=True, map_location="cpu", weights_only=True)
    episode = payload["data"]["episodes"]
    limits = (
        capacity(episode["node_table"][1]),
        capacity(episode["first_table"][1]),
        capacity(episode["edge_tables"][0][1]),
        capacity(episode["edge_tables"][1][1]),
    )
    old_graph = payload["data"]["mechanism_graph"]
    payload["data"]["mechanism_graph"] = {}
    payload = tree_map(upload, payload)
    with np.load(process_path, allow_pickle=False) as archive:
        for field, prior in old_graph.items():
            np.testing.assert_array_equal(np.asarray(prior), archive[field][:len(prior)])
        process = dict(archive)
    # The generated loader's legacy graph check uses the P7 job directory.
    data = PreparedResponseData.from_payload(cast(PreparedResponsePayload, payload))
    data.mechanism_graph = process
    state = cast(
        DependencyState, torch.load(dependency, map_location=device, weights_only=True),
    )

    cell = torch.load(cell_pool, mmap=True, map_location="cpu", weights_only=True)
    offsets = cell["offsets"]
    schedule = all_schedule(offsets)
    farthest = torch.zeros((len(offsets) - 1, 192), dtype=torch.long, device=device)
    static = cell["farthest"]
    if static:
        ids = torch.tensor(list(static), device=device, dtype=torch.long)
        farthest[ids] = torch.stack(list(static.values())).to(device)
    with np.load(work / "priors.npz", allow_pickle=False) as archive:
        annotations = torch.as_tensor(archive["modern_annotations"], device=device)
    with np.load(reliability_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["perts"], data.perturbations["fit"])
        reliability = torch.as_tensor(archive["weight"], device=device)
    return P7Inputs(
        data, state, cell["values"].to(device), offsets.to(device), farthest, schedule,
        limits, annotations, reliability,
    )
