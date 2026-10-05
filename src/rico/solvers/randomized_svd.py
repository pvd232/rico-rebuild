"""Compute a batched randomized singular-value decomposition with PyTorch."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class RandomizedSVDResult:
    """Hold right singular vectors and bounded-transfer diagnostics."""

    right_vectors: np.ndarray
    singular_values: np.ndarray
    projected_rank: int
    batch_count: int
    input_transfer_count: int
    input_transfer_bytes: int


def _rows(
    matrix: np.ndarray,
    batch_rows: int,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield contiguous float32 row batches with their source bounds."""

    for start in range(0, matrix.shape[0], batch_rows):
        stop = min(start + batch_rows, matrix.shape[0])
        yield (
            start,
            stop,
            np.asarray(
                matrix[start:stop],
                dtype=np.float32,
                order="C",
            ),
        )


def _validate_svd_request(
    values: np.ndarray,
    *,
    rank: int,
    oversample: int,
    power_iterations: int,
    batch_rows: int,
    device: str,
) -> torch.device:
    """Validate matrix, rank, batching, and execution-device constraints."""
    if values.ndim != 2:
        raise ValueError("SVD input must be two-dimensional")
    if not np.isfinite(values).all():
        raise ValueError("SVD input must be finite")
    if rank <= 0 or rank >= min(values.shape):
        raise ValueError("SVD rank must be below both input dimensions")
    if oversample < 0 or power_iterations < 0:
        raise ValueError("SVD oversampling and power iterations cannot be negative")
    if batch_rows <= 0:
        raise ValueError("SVD batch size must be positive")
    execution_device = torch.device(device)
    if execution_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return execution_device


def _left_projection(
    values: np.ndarray,
    right_projection: torch.Tensor,
    *,
    batch_rows: int,
) -> tuple[torch.Tensor, int, int]:
    """Multiply row batches by one right projection on its device."""
    projected = torch.empty(
        values.shape[0],
        right_projection.shape[1],
        dtype=torch.float32,
        device=right_projection.device,
    )
    transfer_count = 0
    transfer_bytes = 0
    for start, stop, batch in _rows(values, batch_rows):
        projected[start:stop] = (
            torch.as_tensor(batch, device=right_projection.device) @ right_projection
        )
        transfer_count += 1
        transfer_bytes += int(batch.nbytes)
    return projected, transfer_count, transfer_bytes


def _right_projection(
    values: np.ndarray,
    left_vectors: torch.Tensor,
    *,
    batch_rows: int,
) -> tuple[torch.Tensor, int, int]:
    """Multiply transposed row batches by one left basis on its device."""
    projected = torch.zeros(
        values.shape[1],
        left_vectors.shape[1],
        dtype=torch.float32,
        device=left_vectors.device,
    )
    transfer_count = 0
    transfer_bytes = 0
    for start, stop, batch in _rows(values, batch_rows):
        projected += (
            torch.as_tensor(batch, device=left_vectors.device).T
            @ left_vectors[start:stop]
        )
        transfer_count += 1
        transfer_bytes += int(batch.nbytes)
    return projected, transfer_count, transfer_bytes


def randomized_right_singular_vectors(
    matrix: np.ndarray,
    *,
    rank: int,
    oversample: int,
    power_iterations: int,
    batch_rows: int,
    random_seed: int,
    device: str,
) -> RandomizedSVDResult:
    """Approximate leading right singular vectors using bounded row transfers."""
    values = np.asarray(matrix)
    execution_device = _validate_svd_request(
        values,
        rank=rank,
        oversample=oversample,
        power_iterations=power_iterations,
        batch_rows=batch_rows,
        device=device,
    )

    projected_rank = min(rank + oversample, min(values.shape))
    generator = torch.Generator(device=execution_device)
    generator.manual_seed(random_seed)
    omega = torch.randn(
        values.shape[1],
        projected_rank,
        dtype=torch.float32,
        device=execution_device,
        generator=generator,
    )

    projected, input_transfer_count, input_transfer_bytes = _left_projection(
        values,
        omega,
        batch_rows=batch_rows,
    )
    batch_count = input_transfer_count

    left_vectors = torch.linalg.qr(projected, mode="reduced").Q
    del projected

    for _ in range(power_iterations):
        right_projection, transfer_count, transfer_bytes = _right_projection(
            values,
            left_vectors,
            batch_rows=batch_rows,
        )
        input_transfer_count += transfer_count
        input_transfer_bytes += transfer_bytes
        right_projection = torch.linalg.qr(
            right_projection,
            mode="reduced",
        ).Q
        projected, transfer_count, transfer_bytes = _left_projection(
            values,
            right_projection,
            batch_rows=batch_rows,
        )
        input_transfer_count += transfer_count
        input_transfer_bytes += transfer_bytes
        left_vectors = torch.linalg.qr(projected, mode="reduced").Q
        del projected, right_projection

    compressed_transpose, transfer_count, transfer_bytes = _right_projection(
        values,
        left_vectors,
        batch_rows=batch_rows,
    )
    compressed = compressed_transpose.T
    input_transfer_count += transfer_count
    input_transfer_bytes += transfer_bytes

    _, singular_values, right_vectors = torch.linalg.svd(
        compressed,
        full_matrices=False,
    )

    return RandomizedSVDResult(
        right_vectors=(
            right_vectors[:rank].T.detach().cpu().numpy().astype(np.float32, copy=False)
        ),
        singular_values=(
            singular_values[:rank].detach().cpu().numpy().astype(np.float32, copy=False)
        ),
        projected_rank=projected_rank,
        batch_count=batch_count,
        input_transfer_count=input_transfer_count,
        input_transfer_bytes=input_transfer_bytes,
    )
