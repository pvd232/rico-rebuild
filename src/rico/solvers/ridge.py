"""Prepare and apply ridge encoders for dense response coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class RidgeEncoder:
    """Hold a device-resident decoder and its ridge projection matrix."""

    decoder: torch.Tensor
    projection: torch.Tensor


def prepare_ridge_encoder(
    decoder: np.ndarray,
    *,
    ridge: float,
    device: str,
) -> RidgeEncoder:
    """Validate a decoder and prepare its ridge projection on one device."""

    matrix = np.asarray(decoder, dtype=np.float32, order="C")
    if matrix.ndim != 2:
        raise ValueError("ridge decoder must be two-dimensional")
    if not np.isfinite(matrix).all():
        raise ValueError("ridge decoder must be finite")
    if ridge <= 0.0:
        raise ValueError("ridge must be positive")

    execution_device = torch.device(device)
    if execution_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    decoder_tensor = torch.as_tensor(
        matrix,
        dtype=torch.float32,
        device=execution_device,
    )
    gram = decoder_tensor.T @ decoder_tensor
    identity = torch.eye(
        gram.shape[0],
        dtype=torch.float32,
        device=execution_device,
    )
    projection = decoder_tensor @ torch.linalg.solve(
        gram + ridge * identity,
        identity,
    )
    return RidgeEncoder(
        decoder=decoder_tensor,
        projection=projection,
    )


def encode_ridge(
    values: np.ndarray,
    encoder: RidgeEncoder,
) -> np.ndarray:
    """Encode rows with a prepared ridge projection."""

    matrix = np.asarray(values, dtype=np.float32, order="C")
    if matrix.ndim != 2:
        raise ValueError("ridge input must be two-dimensional")
    if matrix.shape[1] != encoder.decoder.shape[0]:
        raise ValueError("ridge input and decoder axes differ")
    if not np.isfinite(matrix).all():
        raise ValueError("ridge input must be finite")

    encoded = (
        torch.as_tensor(
            matrix,
            dtype=torch.float32,
            device=encoder.decoder.device,
        )
        @ encoder.projection
    )
    return encoded.detach().cpu().numpy().astype(np.float32, copy=False)


def decode_ridge(
    coefficients: np.ndarray,
    decoder: np.ndarray,
) -> np.ndarray:
    """Decode coefficient rows through the supplied basis."""

    encoded = np.asarray(coefficients, dtype=np.float32, order="C")
    basis = np.asarray(decoder, dtype=np.float32, order="C")
    if encoded.ndim != 2 or basis.ndim != 2:
        raise ValueError("ridge coefficients and decoder must be matrices")
    if encoded.shape[1] != basis.shape[1]:
        raise ValueError("ridge coefficient and decoder widths differ")
    return np.asarray(encoded @ basis.T, dtype=np.float32, order="C")
