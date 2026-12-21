"""Project the FIT perturbation responses for the selected control subtraction."""

from __future__ import annotations

from typing import Literal

import numpy as np

KeyGeometry = Literal[
    "coefficient_white", "coefficient_rms", "decoded_white", "decoded_rms"
]


def build_key_geometry(
    coefficients: np.ndarray,
    decoder: np.ndarray,
    kind: KeyGeometry,
    dimensions: int = 64,
    gain: float = 0.2,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Project observed coefficients in coefficient or decoded-gene geometry.

    For decoded geometry, A A.T = C (B_center.T B_center) C.T. SVD therefore
    keeps the dominant response directions without decomposing the full gene matrix.
    SVD precedes centering. The white option divides each projected coordinate
    by its FIT standard deviation. The RMS option uses one scale for the block.
    """
    c = np.asarray(coefficients, np.float32)
    b = np.asarray(decoder, np.float64)
    if (
        c.ndim != 2
        or b.ndim != 2
        or c.shape[1] != b.shape[1]
        or min(c.shape) < dimensions
    ):
        raise ValueError("Observed coefficients and response decoder must align")
    if (
        kind
        not in ("coefficient_white", "coefficient_rms", "decoded_white", "decoded_rms")
        or not np.isfinite(c).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Unknown or nonfinite key geometry")
    metric = np.eye(c.shape[1], dtype=np.float32)
    eigenvalues = np.ones(c.shape[1], dtype=np.float64)
    if kind.startswith("decoded"):
        centered = b - b.mean(0, keepdims=True)
        gram = centered.T @ centered
        eigenvalues, vectors = np.linalg.eigh(gram)
        if eigenvalues.min() < -1e-7:
            raise ValueError("Decoded Pearson Gram matrix is not positive semidefinite")
        metric = (vectors * np.sqrt(np.maximum(eigenvalues, 0))[None, :]).astype(
            np.float32
        )
    x = c if kind.startswith("coefficient") else c @ metric
    _, singular, vh = np.linalg.svd(x, full_matrices=False)
    projection = vh[:dimensions].T.astype(np.float32)
    projected = x @ projection
    mean = projected.mean(0, keepdims=True)
    centered_coordinates = projected - mean
    if kind.endswith("white"):
        scale = np.maximum(projected.std(0, keepdims=True), 1e-6)
    else:
        rms = float(np.sqrt(np.mean(centered_coordinates.astype(np.float64) ** 2)))
        scale = np.full((1, dimensions), max(rms, 1e-6), dtype=np.float32)
    key = (gain * centered_coordinates / scale).astype(np.float32)
    return key, {
        "metric_map": metric,
        "projection": projection,
        "mean": mean,
        "scale": scale,
        "singular_values": singular,
        "gram_eigenvalues": eigenvalues,
    }
