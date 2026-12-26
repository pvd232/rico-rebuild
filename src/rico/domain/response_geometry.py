"""Fit the response frame and cell geometry on FIT observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from rico.config import ResponseGeometryConfig
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.global_response import project_global_cells
from rico.domain.mil.serialization import tensor_sha256
from rico.files import FileSource, open_binary


@dataclass(frozen=True)
class ResponseGeometry:
    """Carry FIT coefficients, projection frames and the untrained teacher cell pool."""

    state: dict[str, torch.Tensor | dict[str, torch.Tensor] | str]
    cell_values: torch.Tensor
    cell_offsets: np.ndarray
    farthest: dict[int, np.ndarray]
    gene_ids: np.ndarray
    perturbations: tuple[str, ...]
    global_proof: dict[str, Any] | None = None


@torch.no_grad()
def fit_projection(
    values: torch.Tensor, width: int, *, center: bool, whiten: bool
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Fit one signed SVD frame using only the supplied FIT matrix."""
    mean = (
        values.mean(0, keepdim=True) if center else values.new_zeros(1, values.shape[1])
    )
    _, singular, right = torch.linalg.svd((values - mean).double(), full_matrices=False)
    projection = right[:width].T.float()
    if whiten:
        projection = projection / singular[:width].float().clamp_min(1e-6)[None]
    pivot = projection.abs().argmax(0)
    sign = projection[pivot, torch.arange(width, device=values.device)].sign()
    projection *= torch.where(sign == 0, torch.ones_like(sign), sign)[None]
    return (values - mean) @ projection, {"projection": projection, "mean": mean}


@torch.no_grad()
def fit_response_basis(
    responses: torch.Tensor, config: ResponseGeometryConfig = ResponseGeometryConfig()
) -> torch.Tensor:
    """Build the QR frame from FIT perturbation means and retain its leading directions."""
    if responses.ndim != 2 or min(responses.shape) < config.frame_width:
        raise ValueError(
            f"Response basis requires at least {config.frame_width} FIT rows and genes"
        )
    responses = responses.float()
    values, left = torch.linalg.eigh(responses @ responses.T)
    initial = (responses.T @ left[:, -config.frame_width :]) / values[
        -config.frame_width :
    ].clamp_min(1e-10).sqrt()[None]
    basis, triangular = torch.linalg.qr(initial.flip(1).contiguous(), mode="reduced")
    basis *= torch.where(triangular.diag() < 0, -1.0, 1.0)[None]
    return basis[:, : config.basis_width].contiguous()


def _project_fit_cells(
    source: FileSource,
    shape: tuple[int, int],
    selected: np.ndarray,
    projection: torch.Tensor,
) -> torch.Tensor:
    """Project FIT rows from the float32 NPY file written by response_populations.

    VIPER supplies a binary stream. Read at most 4,096 cells per block and
    scatter the projected rows into perturbation order. The full cell-by-gene
    matrix can exceed 5 GB, so only the projected coordinates stay in memory.
    """
    rows, genes = shape
    positions = np.full(rows, -1, dtype=np.int64)
    positions[selected] = np.arange(len(selected))
    result = projection.new_empty(len(selected), projection.shape[1])
    with open_binary(source) as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Expected a NumPy 1.0 cell residual file")
        dimensions, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if dimensions != shape or fortran or dtype != np.dtype(np.float32):
            raise ValueError(
                "Cell residuals must match the row-major float32 cell and gene axes"
            )
        for start in range(0, rows, 4096):
            stop = min(rows, start + 4096)
            size = (stop - start) * genes * dtype.itemsize
            data = stream.read(size)
            if len(data) != size:
                raise ValueError("Truncated cell residual matrix")
            block = np.frombuffer(data, dtype=dtype).reshape(stop - start, genes)
            dest = positions[start:stop]
            keep = dest >= 0
            if keep.any():
                values = torch.as_tensor(block[keep], device=projection.device)
                result[torch.as_tensor(dest[keep], device=projection.device)] = (
                    values @ projection
                )
        if stream.read(1):
            raise ValueError("Extra bytes after cell residual matrix")
    return result


def choose_response_basis(
    response: torch.Tensor,
    config: ResponseGeometryConfig,
    basis_override: torch.Tensor | None,
) -> torch.Tensor:
    if basis_override is None:
        return fit_response_basis(response, config)
    if basis_override.shape != (response.shape[1], config.basis_width) or not bool(
        basis_override.isfinite().all()
    ):
        raise ValueError("Fixed response basis has invalid dimensions or values")
    return basis_override.to(device=response.device, dtype=response.dtype)


@torch.no_grad()
def build_response_geometry(
    residuals_path: FileSource,
    cell_residuals_path: FileSource | None,
    partitions: PerturbationSplitOrder,
    *,
    device: str,
    config: ResponseGeometryConfig = ResponseGeometryConfig(),
    global_atlas: FileSource | None = None,
    basis_override: torch.Tensor | None = None,
) -> ResponseGeometry:
    """Derive response coordinates, reliability and sampling from FIT cells only."""
    global_metadata: tuple[np.ndarray, np.ndarray] | None = None
    with (
        open_binary(residuals_path) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        subtraction = (
            str(archive["control_subtraction"].item())
            if "control_subtraction" in archive
            else "matched"
        )
        names = archive["perturbation_labels"].astype(str)
        splits = archive["split_labels"].astype(str)
        cell_names = archive["residual_cell_perturbation_labels"].astype(str)
        cell_splits = archive["residual_cell_split_labels"].astype(str)
        genes = archive["response_gene_ids"].astype(str)
        index = {str(name): row for row, name in enumerate(names)}
        rows = np.asarray([index[name] for name in partitions.fit], dtype=np.int64)
        if len(index) != len(names) or not np.all(splits[rows] == "fit"):
            raise ValueError("Response rows do not match the adopted FIT partition")
        response = torch.as_tensor(
            archive[
                "global_control_truth" if global_atlas is not None else "residuals"
            ][rows],
            dtype=torch.float32,
            device=device,
        )
        if global_atlas is not None:
            subtraction = "global"
            global_metadata = (
                archive["residual_cell_ids"].astype(str),
                archive["cell_offsets"],
            )
    if not torch.isfinite(response).all():
        raise ValueError("FIT responses must be finite")
    basis = choose_response_basis(response, config, basis_override)
    memory = response @ basis
    family, family_frame = fit_projection(
        memory, config.family_width, center=True, whiten=config.family_whiten
    )
    target, response_frame = fit_projection(
        memory, config.cell_width, center=False, whiten=False
    )
    standardized = (memory - memory.mean(0)) / memory.std(0, unbiased=False).clamp_min(
        1e-6
    )
    anchor, anchor_frame = fit_projection(
        standardized, config.anchor_width, center=False, whiten=False
    )
    if len(cell_splits) != len(cell_names):
        raise ValueError("Cell residual dimensions differ from the declared axes")
    cells = [
        np.flatnonzero((cell_names == name) & (cell_splits == "fit"))
        for name in partitions.fit
    ]
    counts = np.asarray([len(rows) for rows in cells], dtype=np.int64)
    if np.any(counts == 0):
        raise ValueError("Every FIT perturbation requires observed residual cells")
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), counts.cumsum()))
    selected = np.concatenate(cells)
    projection = basis @ response_frame["projection"]
    global_proof = None
    if global_atlas is None:
        if cell_residuals_path is None:
            raise ValueError("State-matched geometry requires the native residual file")
        projected = _project_fit_cells(
            cell_residuals_path, (len(cell_names), len(genes)), selected, projection
        )
    else:
        assert global_metadata is not None
        cell_ids, original_offsets = global_metadata
        projected, global_proof = project_global_cells(
            global_atlas,
            cell_ids,
            cell_names,
            original_offsets,
            selected,
            counts,
            genes,
            response,
            projection,
        )
    if not torch.isfinite(projected).all():
        raise ValueError("FIT cell projections must be finite")
    mean = projected.mean(0)
    std = projected.std(0, unbiased=False).clamp_min(1e-6)
    values = (projected - mean) / std
    owner = torch.repeat_interleave(
        torch.arange(len(counts), device=device), torch.as_tensor(counts, device=device)
    )
    sums = projected.new_zeros(len(counts), projected.shape[1]).index_add_(
        0, owner, projected
    )
    squares = torch.zeros_like(sums).index_add_(0, owner, projected.square())
    count = torch.as_tensor(counts, device=device).float()[:, None]
    means = sums / count
    variance = (
        (squares - count * means.square()) / (count - 1).clamp_min(1)
    ).clamp_min(0)
    signal = means.square().sum(1)
    noise = (variance / count).sum(1)
    reliability = ((signal - noise).clamp_min(0) / signal.clamp_min(1e-12)).float()
    geometry = (projected / std).cpu().numpy()
    farthest = {}
    for index, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        group = geometry[lo:hi]
        radius = np.square(group - group.mean(0)).sum(1)
        farthest[index] = np.sort(
            np.argsort(-radius, kind="stable")[: min(config.farthest_cells, len(group))]
            + lo
        )
    state: dict[str, torch.Tensor | dict[str, torch.Tensor] | str] = {
        "control_subtraction": subtraction,
        "basis": basis,
        "encoder": basis.clone(),
        "basis_sha256": tensor_sha256(basis),
        "memory": memory,
        "family_target": family,
        "family_frame": family_frame,
        "response_target": target,
        "response_frame": response_frame,
        "anchor_target": anchor,
        "anchor_frame": anchor_frame,
        "anchors": F.normalize(anchor, dim=1),
        # Only the graph shares its 64 channels with GenePT. Keep cell bags
        # at their fitted width for the attention teacher.
        "graph_values": F.pad(
            (target - target.mean(0)) / target.std(0, unbiased=False).clamp_min(1e-6),
            (0, 64 - target.shape[1]),
        ),
        "memory_mean": memory.mean(0),
        "memory_std": memory.std(0, unbiased=False).clamp_min(1e-6),
        "cell_mean": mean,
        "cell_std": std,
        "reliability_raw": reliability,
        "reliability": reliability / reliability.mean().clamp_min(1e-8),
        "farthest_sha256": tensor_sha256(
            torch.as_tensor(np.concatenate(list(farthest.values())))
        ),
    }
    return ResponseGeometry(
        state, values, offsets, farthest, genes, partitions.fit, global_proof
    )
