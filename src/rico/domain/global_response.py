"""Project the same FIT cells around the QC-selected global control mean."""

from __future__ import annotations

import hashlib
from typing import Any

import h5py
import numpy as np
import torch

from rico.files import FileSource, open_binary
from rico.hashing import ordered_strings_sha256


def half_assignments(offsets: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Match the original five split-half draws for every retained FIT cell."""
    rows = int(offsets[-1])
    dest = np.full(rows, -1, dtype=np.int64)
    dest[selected] = np.arange(len(selected))
    rng = np.random.default_rng(123465)
    halves = np.full((5, len(selected)), -1, dtype=np.int8)
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        count = int(hi - lo)
        for mode, budget in enumerate((count, 20, 40, 80)):
            n = min(count, budget)
            n -= n % 2
            if n < 4 or count < budget:
                continue
            for replicate in range(5):
                positions = rng.permutation(count)[:n]
                if mode == 0:
                    for half in (0, 1):
                        target = dest[
                            lo + positions[half * (n // 2) : (half + 1) * (n // 2)]
                        ]
                        halves[replicate, target[target >= 0]] = half
    return halves


def qc_control_mean(
    matrix: h5py.Dataset, controls: np.ndarray, columns: np.ndarray, block_size: int
) -> np.ndarray:
    """Average exactly the QC-selected controls in the declared gene order."""
    total = np.zeros(len(columns), dtype=np.float64)
    for start in range(0, len(controls), block_size):
        stop = min(start + block_size, len(controls))
        keep = controls[start:stop]
        if keep.any():
            total += matrix[start:stop][keep][:, columns].sum(0, dtype=np.float64)
    return total / controls.sum()


@torch.no_grad()
def project_global_cells(
    atlas: FileSource,
    cell_ids: np.ndarray,
    cell_names: np.ndarray,
    offsets: np.ndarray,
    selected: np.ndarray,
    counts: np.ndarray,
    genes: np.ndarray,
    response: torch.Tensor,
    projection: torch.Tensor,
    *,
    expected_controls: int = 10462,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Subtract one QC-control mean and stream the exact selected cell rows.

    The hash is over float32 residual bytes in increasing atlas-row order.
    Both basis arms must have the same hash and the same FIT/control axes.
    Split-half assignments reproduce the original diagnostic draws by cell ID.
    """
    total = int(counts.sum())
    if len(selected) != total or len(np.unique(selected)) != total:
        raise ValueError("Global residual FIT cell selection differs")
    n, width = response.shape
    owner = np.repeat(np.arange(n, dtype=np.int64), counts)
    halves = half_assignments(offsets, selected)
    device = projection.device
    projected = projection.new_empty(total, projection.shape[1])
    sums = torch.zeros((n, width), dtype=torch.float64, device=device)
    half_sums = torch.zeros((5, 2 * n, width), dtype=torch.float64, device=device)
    half_counts = np.zeros((5, 2 * n), dtype=np.int64)
    digest = hashlib.sha256()
    squared = torch.zeros((), dtype=torch.float64, device=device)
    with open_binary(atlas) as stream, h5py.File(stream, "r") as h:
        if h["uns/rico_slim_atlas/expression_surface"][()] != b"log1p_cp10k":
            raise ValueError("Expected the fixed normalized QC atlas")
        labels = h["obs/gene"]
        names = labels["categories"].asstr()[:][labels["codes"][:]]
        bars = h["obs/cell_barcode"].asstr()[:]
        lookup = {v: i for i, v in enumerate(bars)}
        gene_lookup = {v: i for i, v in enumerate(h["var/gene_id"].asstr()[:])}
        columns = np.asarray([gene_lookup[v] for v in genes])
        rows = np.asarray([lookup[v] for v in cell_ids[selected]], dtype=np.int64)
        controls = names == "non-targeting"
        if (
            len(lookup) != len(bars)
            or len(np.unique(rows)) != total
            or not np.array_equal(names[rows], cell_names[selected])
            or int(controls.sum()) != expected_controls
            or controls[rows].any()
        ):
            raise ValueError("Global residual control or treated-cell identity differs")
        dest = np.full(len(bars), -1, dtype=np.int64)
        dest[rows] = np.arange(total)
        matrix = h["X"]
        if matrix.dtype != np.dtype("float32"):
            raise ValueError("Normalized atlas must be float32")
        # Read only selected QC controls and FIT cells into response arrays.
        block_size = 4848
        reference = qc_control_mean(matrix, controls, columns, block_size)
        for start in range(0, len(bars), block_size):
            stop = min(start + block_size, len(bars))
            positions = dest[start:stop]
            keep = positions >= 0
            if not keep.any():
                continue
            positions = positions[keep]
            raw = np.ascontiguousarray(
                matrix[start:stop][keep][:, columns] - reference, dtype=np.float32
            )
            digest.update(raw.tobytes())
            values = torch.as_tensor(raw, device=device)
            projected[torch.as_tensor(positions, device=device)] = values @ projection
            owners = owner[positions]
            double = values.double()
            sums.index_add_(0, torch.as_tensor(owners, device=device), double)
            squared.add_(double.square().sum())
            for rep in range(5):
                assignment = halves[rep, positions]
                used = assignment >= 0
                if used.any():
                    index = 2 * owners[used] + assignment[used]
                    half_sums[rep].index_add_(
                        0,
                        torch.as_tensor(index, device=device),
                        double[torch.as_tensor(used, device=device)],
                    )
                    np.add.at(half_counts[rep], index, 1)
    means = sums / torch.as_tensor(counts, dtype=torch.float64, device=device)[:, None]
    error = float((means - response.double()).abs().amax())
    if error >= 2e-5 or not bool(projected.isfinite().all()):
        raise ValueError(f"Global residual means differ from fixed truth: {error}")
    # All split-half scores use the exact original random half assignments,
    # with float64 summation of the original float32 residual values.
    denom = torch.as_tensor(half_counts, device=device).clamp_min(1)[..., None]
    avg = (half_sums / denom).reshape(5, n, 2, width)
    centered = avg - avg.mean(-1, keepdim=True)
    unit = centered / centered.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    correlation = (unit[:, :, 0] * unit[:, :, 1]).sum(-1).mean(0).cpu().numpy()
    supported = (counts >= 4) & (half_counts.reshape(5, n, 2).min(axis=(0, 2)) >= 2)
    proof = dict(
        global_residual_sha256=digest.hexdigest(),
        global_control_mean_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
        global_control_ids_sha256=ordered_strings_sha256(bars[controls].tolist()),
        fit_cell_ids_sha256=ordered_strings_sha256(cell_ids[selected].tolist()),
        control_count=expected_controls,
        fit_cell_count=total,
        max_global_truth_error=error,
        residual_rms=float((squared / (total * width)).sqrt()),
        split_half=[
            float(v) if valid else None
            for v, valid in zip(correlation, supported, strict=True)
        ],
    )
    return projected, proof
