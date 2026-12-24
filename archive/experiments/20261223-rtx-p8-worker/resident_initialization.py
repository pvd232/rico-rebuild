"""Compute the P7 FIT-only initial state without a host-side eigensolver."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

FIT = 1703
WIDTH = 256


def _rotate_columns(matrix: Tensor, partners: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    return torch.addcmul(matrix * cosine, matrix.index_select(1, partners), -sine)


@torch.no_grad()
def symmetric_eigen(matrix: Tensor, *, vectors: bool) -> tuple[Tensor, Tensor | None]:
    """Diagonalize a CUDA Gram matrix with scheduled disjoint Jacobi rotations."""
    if (
        matrix.device.type != "cuda"
        or matrix.dtype != torch.float64
        or matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[0] != matrix.shape[1]
    ):
        raise ValueError("A symmetric CUDA float64 matrix is required")
    original = matrix
    original_size = len(matrix)
    size = original_size + original_size % 2
    matrix = F.pad(matrix, (0, size - original_size, 0, size - original_size))
    index = torch.arange(size, device=matrix.device)
    rounds = index[:-1, None]
    schedule = torch.where(
        index == size - 1,
        rounds,
        torch.where(
            index == rounds, size - 1, (2 * rounds - index + size - 1) % (size - 1),
        ),
    ).unbind()
    basis = torch.eye(size, device=matrix.device, dtype=matrix.dtype) if vectors else None
    # The pinned FIT Gram reaches the off-diagonal bound after 18 sweeps.
    # Leave headroom for the response and smaller program Gram matrices.
    for _ in range(24):
        for partners in schedule:
            diagonal = matrix.diagonal()
            pivot = (matrix[index, partners] + matrix[partners, index]) * 0.5
            difference = diagonal[partners] - diagonal
            sign = torch.where(
                (difference > 0) | ((difference == 0) & (index < partners)), 1.0, -1.0,
            )
            denominator = difference.abs() + torch.hypot(difference, 2 * pivot)
            denominator = torch.where(denominator == 0, 1.0, denominator)
            tangent = 2 * sign * pivot / denominator
            cosine = (1 + tangent.square()).rsqrt()
            sine = tangent * cosine
            matrix = _rotate_columns(matrix, partners, cosine, sine)
            matrix = _rotate_columns(matrix.T, partners, cosine, sine).T
            matrix[index, partners] = 0
            if basis is not None:
                basis = _rotate_columns(basis, partners, cosine, sine)
    diagonal = matrix.diagonal()
    residual = (matrix - diagonal.diag()).abs().sum(1).amax()
    torch.ops.aten._assert_async.msg(
        residual <= 1e-10 * diagonal.abs().amax().clamp_min(1),
        "FIT initial eigensolver did not reach its error bound",
    )
    diagonal, order = diagonal[:original_size].sort(descending=True)
    if basis is None:
        return diagonal, None
    axes = basis[:original_size, :original_size].index_select(1, order)
    eigen_error = (original @ axes - axes * diagonal).abs().amax()
    torch.ops.aten._assert_async.msg(
        eigen_error <= 1e-10 * diagonal.abs().amax().clamp_min(1),
        "Returned FIT eigenpairs differ from the input Gram matrix",
    )
    return diagonal, axes


def _normalize(projected: Tensor) -> Tensor:
    fit = projected[:FIT]
    return (projected - fit.mean(0)) / fit.std(0, unbiased=False).clamp_min(1e-6)


@torch.no_grad()
def prepare_annotations(annotations: Tensor, fit_truth: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return the FIT-scaled design, fixed teacher identity, and initial G weights."""
    if (
        annotations.device.type != "cuda"
        or annotations.device != fit_truth.device
        or annotations.shape != (2057, 6766)
        or fit_truth.shape != (FIT, 5000)
    ):
        raise ValueError("The pinned P7 annotation and FIT response axes must share one CUDA device")
    raw = annotations.double()
    fit = raw[:FIT]
    sd = fit.std(0, unbiased=False)
    floor = (0.01 * sd.square().mean().sqrt()).clamp_min(1e-6)
    raw = (raw - fit.mean(0)) / sd.clamp_min(floor)
    raw = raw - raw[:FIT].mean(0)
    inactive = raw[:FIT].abs().amax(0) == 0
    raw = raw.masked_fill(inactive, 0)
    fit = raw[:FIT]
    values, vectors = symmetric_eigen(fit @ fit.T, vectors=True)
    assert vectors is not None
    torch.ops.aten._assert_async.msg(
        (inactive.sum() == 403) & (values[WIDTH - 1] > values[WIDTH]) & (values[WIDTH - 1] > 0),
        "FIT annotation support or top eigenspace differs",
    )
    scale = math.sqrt(raw.shape[1])
    design = (raw / scale).float()
    weights = (fit.T @ vectors[:, :WIDTH]) / values[:WIDTH].sqrt()
    weights = weights * weights.gather(0, weights.abs().argmax(0, keepdim=True)).sign()
    weights = weights.masked_fill(inactive[:, None], 0)
    weights = weights * scale / (fit @ weights).std(0, unbiased=False)
    teacher_identity = _normalize(design @ weights.float())

    y = fit_truth.double()
    y = y - y.mean(0)
    spectrum, directions = symmetric_eigen(y @ y.T, vectors=True)
    assert directions is not None
    torch.ops.aten._assert_async.msg(
        (spectrum[WIDTH - 1] > spectrum[WIDTH]) & (spectrum[WIDTH - 1] > 0),
        "FIT response eigenspace differs",
    )
    scores = directions[:, :WIDTH] * spectrum[:WIDTH].sqrt()
    scores = scores * scores.gather(0, scores.abs().argmax(0, keepdim=True)).sign()
    gx = design[:FIT].double()
    spectral, _ = symmetric_eigen(gx @ gx.T, vectors=False)
    rate = spectral[0].reciprocal()
    initial = rate * (gx.T @ scores)
    initial = initial + rate * (gx.T @ (scores - gx @ initial))
    scales = (gx @ initial).std(0, unbiased=False)
    torch.ops.aten._assert_async.msg(
        (scales.isfinite() & (scales > 0)).all(), "Invalid FIT response projection scale",
    )
    initial = (initial / scales).float()
    deviation = (gx @ initial.double()).std(0, unbiased=False)
    torch.ops.aten._assert_async.msg(
        ((deviation - 1).abs() <= 2e-5).all(), "Initial G projection lost unit FIT scale",
    )
    return design, teacher_identity, initial
