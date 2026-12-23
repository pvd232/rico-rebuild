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

from rico.domain.mil.inputs import PreparedRegulatoryEpisodes, PreparedResponseData
from rico.domain.mil.tensors import DependencyState, PreparedResponsePayload

PROCESS_DIGEST = "14028f23578705c9058b37381c24b96993e2df25902d628ce467946dec7de3d3"
MANIFEST_DIGEST = "de578cdfbd51cb9ea2860b8adf49b2183ebe3797bb49a3368f79d6366b91d45d"
PRIOR_DIGEST = "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94"
RELIABILITY_DIGEST = "9952b9964dfa8bc2f512c7635c3072c05011a2385f421a5d2f949fc26e2d53db"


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


def cpu_offsets(offsets: Tensor, end: int, rows: int, *, nonempty: bool) -> None:
    """Validate static CSR metadata before uploading it to the worker GPU."""
    if offsets.device.type != "cpu" or offsets.dtype != torch.long or offsets.shape != (rows + 1,):
        raise ValueError("CSR offsets require one CPU int64 pointer per row boundary")
    differences = offsets.diff()
    if (
        int(offsets[0]) != 0
        or int(offsets[-1]) != end
        or not (differences >= int(nonempty)).all()
    ):
        raise ValueError("CSR offsets fail monotonicity, layout or endpoint checks")


def farthest_ingress(
    static: dict[int, Tensor], offsets: Tensor, device: torch.device,
) -> Tensor:
    """Pack the 192-cell memberships used only by long FIT bags."""
    lengths = offsets.diff()
    ids = torch.nonzero(lengths > 192).flatten()
    farthest = torch.zeros((len(lengths), 192), dtype=torch.long, device=device)
    if len(ids) == 0:
        return farthest
    rows = [static[index] for index in ids.tolist()]
    if any(row.dtype != torch.long or row.shape != (192,) for row in rows):
        raise ValueError("A long FIT bag lacks 192 int64 farthest-cell indices")
    selected = torch.stack(rows)
    starts = offsets[ids, None]
    stops = offsets[ids + 1, None]
    if (
        not ((selected >= starts) & (selected < stops)).all()
        or not (selected.sort(dim=1).values.diff(dim=1) > 0).all()
    ):
        raise ValueError("Invalid farthest-cell membership")
    farthest[ids.to(device)] = selected.to(device)
    return farthest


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


def graph_limits(payload: PreparedResponsePayload) -> tuple[int, int, int, int]:
    """Validate static prepared graph axes and bound a pack of distinct roots."""
    if payload["schema_version"] != 2:
        raise ValueError("Expected P7 prepared response schema 2")
    episode = payload["data"]["episodes"]
    rows = len(episode["root_table"])
    for table in (episode["node_table"], episode["first_table"]):
        cpu_offsets(table[1], len(table[0]), rows, nonempty=True)
    for arrays, pointer in episode["edge_tables"]:
        if len({len(array) for array in arrays}) != 1:
            raise ValueError("P7 edge table arrays differ in length")
        cpu_offsets(pointer, len(arrays[0]), rows, nonempty=False)
    roots = torch.cat(tuple(episode["roots"].values()))
    if len(roots.unique()) != len(roots) or not ((0 <= roots) & (roots < rows)).all():
        raise ValueError("Prepared perturbation roots must be distinct and in range")
    return (
        capacity(episode["node_table"][1]),
        capacity(episode["first_table"][1]),
        capacity(episode["edge_tables"][0][1]),
        capacity(episode["edge_tables"][1][1]),
    )


def load_p7(
    work: Path, process_path: Path, reliability_path: Path, device: torch.device,
) -> P7Inputs:
    """Read FIT-only assets and upload tensors once; keep graph metadata at ingress."""
    if device.type != "cuda":
        raise ValueError("P7 inputs require CUDA")
    root = work / "sensitivity/independent"
    manifest_path = root / "manifest.json"
    readback(manifest_path, MANIFEST_DIGEST)
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["schema_version"] != 2 or manifest["scope"]["hold_outcomes_in_training_inputs"]:
        raise ValueError("The prepared P7 manifest must exclude HOLD outcomes from training")

    def upload(value: object) -> object:
        return value.to(device=device) if isinstance(value, Tensor) else value

    response = root / "response_data.pt"
    dependency = root / "dependency.pt"
    cell_pool = root / "cell_pool.pt"
    for path in (response, dependency, cell_pool):
        readback(path, manifest["files"][path.stem]["sha256"])
    payload = cast(
        PreparedResponsePayload, torch.load(response, mmap=True, map_location="cpu", weights_only=True),
    )
    limits = graph_limits(payload)
    fields = payload["data"]
    with process_path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != PROCESS_DIGEST:
            raise ValueError("P7 process graph digest differs")
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as archive:
            for field, prior in fields["mechanism_graph"].items():
                np.testing.assert_array_equal(np.asarray(prior), archive[field][:len(prior)])
            process = dict(archive)
    fields["templates"] = {}
    fields["mechanism_graph"] = {}
    fields = tree_map(upload, fields)
    data = PreparedResponseData(
        response_deltas=fields["response_deltas"], fit_truth=fields["fit_truth"],
        fit_loss_targets=fields["fit_loss_targets"], identity=fields["identity"],
        split_rows=fields["split_rows"], perturbations=fields["perturbations"],
        gene_ids=fields["gene_ids"], episodes=PreparedRegulatoryEpisodes(fields["episodes"]),
        templates={}, mechanism_graph=process, normalized_responses=fields["normalized_responses"],
        gene_mse_scale=fields["gene_mse_scale"], interaction_scalar=fields["interaction_scalar"],
        offsets=fields["offsets"],
    )
    state = cast(
        DependencyState, torch.load(dependency, map_location=device, weights_only=True),
    )

    cell = torch.load(cell_pool, mmap=True, map_location="cpu", weights_only=True)
    offsets = cell["offsets"]
    cpu_offsets(offsets, len(cell["values"]), 1703, nonempty=True)
    schedule = all_schedule(offsets)
    farthest = farthest_ingress(cell["farthest"], offsets, device)
    readback(work / "priors.npz", PRIOR_DIGEST)
    with np.load(work / "priors.npz", allow_pickle=False) as archive:
        annotations = torch.as_tensor(archive["modern_annotations"], device=device)
    readback(reliability_path, RELIABILITY_DIGEST)
    with np.load(reliability_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["perts"], data.perturbations["fit"])
        reliability = torch.as_tensor(archive["weight"], device=device)
    return P7Inputs(
        data, state, cell["values"].to(device), offsets.to(device), farthest, schedule,
        limits, annotations, reliability,
    )
