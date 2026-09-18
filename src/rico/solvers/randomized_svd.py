from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class RandomizedSVDResult:
    right_vectors: np.ndarray
    singular_values: np.ndarray
    projected_rank: int
    batch_count: int
    input_transfer_count: int
    input_transfer_bytes: int


def _rows(
    matrix: np.ndarray,
    batch_rows: int,
):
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
    values = np.asarray(matrix)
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

    projected = torch.empty(
        values.shape[0],
        projected_rank,
        dtype=torch.float32,
        device=execution_device,
    )
    batch_count = 0
    input_transfer_count = 0
    input_transfer_bytes = 0

    for start, stop, batch in _rows(values, batch_rows):
        batch_tensor = torch.as_tensor(batch, device=execution_device)
        projected[start:stop] = batch_tensor @ omega
        batch_count += 1
        input_transfer_count += 1
        input_transfer_bytes += int(batch.nbytes)

    left_vectors = torch.linalg.qr(projected, mode="reduced").Q
    del projected

    for _ in range(power_iterations):
        right_projection = torch.zeros(
            values.shape[1],
            projected_rank,
            dtype=torch.float32,
            device=execution_device,
        )
        for start, stop, batch in _rows(values, batch_rows):
            batch_tensor = torch.as_tensor(batch, device=execution_device)
            right_projection += batch_tensor.T @ left_vectors[start:stop]
            input_transfer_count += 1
            input_transfer_bytes += int(batch.nbytes)

        right_projection = torch.linalg.qr(
            right_projection,
            mode="reduced",
        ).Q
        projected = torch.empty(
            values.shape[0],
            projected_rank,
            dtype=torch.float32,
            device=execution_device,
        )
        for start, stop, batch in _rows(values, batch_rows):
            batch_tensor = torch.as_tensor(batch, device=execution_device)
            projected[start:stop] = batch_tensor @ right_projection
            input_transfer_count += 1
            input_transfer_bytes += int(batch.nbytes)

        left_vectors = torch.linalg.qr(projected, mode="reduced").Q
        del projected, right_projection

    compressed = torch.zeros(
        projected_rank,
        values.shape[1],
        dtype=torch.float32,
        device=execution_device,
    )
    for start, stop, batch in _rows(values, batch_rows):
        batch_tensor = torch.as_tensor(batch, device=execution_device)
        compressed += left_vectors[start:stop].T @ batch_tensor
        input_transfer_count += 1
        input_transfer_bytes += int(batch.nbytes)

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
