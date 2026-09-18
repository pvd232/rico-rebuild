"""Prepare and solve dense nonnegative least-squares projections."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class DenseNNLSKernel:
    """Hold a device-resident basis, Gram matrix, and stable step size."""

    basis: torch.Tensor
    gram: torch.Tensor
    step_size: torch.Tensor


@dataclass(frozen=True)
class DenseNNLSResult:
    """Hold projected coefficients and convergence diagnostics."""

    coefficients: np.ndarray
    reconstruction_rmse: np.ndarray
    completed_iterations: int
    converged: bool
    maximum_update: float
    maximum_kkt_violation: float


def prepare_dense_nnls(
    basis: np.ndarray,
    *,
    device: str,
) -> DenseNNLSKernel:
    """Validate and prepare one dense NNLS basis on the selected device."""

    matrix = np.asarray(basis, dtype=np.float32, order="C")
    if matrix.ndim != 2:
        raise ValueError("NNLS basis must be two-dimensional")
    if not np.isfinite(matrix).all():
        raise ValueError("NNLS basis must be finite")

    execution_device = torch.device(device)
    if execution_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    basis_tensor = torch.as_tensor(
        matrix,
        dtype=torch.float32,
        device=execution_device,
    )
    gram = basis_tensor.T @ basis_tensor
    spectral_norm = torch.linalg.matrix_norm(gram, ord=2)
    if float(spectral_norm.item()) <= 0.0:
        raise ValueError("NNLS basis has zero spectral norm")

    return DenseNNLSKernel(
        basis=basis_tensor,
        gram=gram,
        step_size=torch.reciprocal(spectral_norm),
    )


def solve_dense_nnls(
    expression: np.ndarray,
    kernel: DenseNNLSKernel,
    *,
    max_iterations: int,
    tolerance: float,
) -> DenseNNLSResult:
    """Solve a batch of nonnegative projections with projected gradients."""

    values = np.asarray(expression, dtype=np.float32, order="C")
    if values.ndim != 2:
        raise ValueError("NNLS expression must be two-dimensional")
    if values.shape[1] != kernel.basis.shape[0]:
        raise ValueError("NNLS expression and basis gene axes differ")
    if not np.isfinite(values).all():
        raise ValueError("NNLS expression must be finite")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")

    expression_tensor = torch.as_tensor(
        values,
        dtype=torch.float32,
        device=kernel.basis.device,
    )
    cross_product = expression_tensor @ kernel.basis
    coefficients = torch.relu(cross_product)

    completed_iterations = 0
    maximum_update = float("inf")
    converged = False

    for iteration in range(max_iterations):
        previous = coefficients
        gradient = coefficients @ kernel.gram - cross_product
        coefficients = torch.clamp(
            coefficients - kernel.step_size * gradient,
            min=0.0,
        )
        maximum_update = float(torch.max(torch.abs(coefficients - previous)).item())
        completed_iterations = iteration + 1
        if maximum_update <= tolerance:
            converged = True
            break

    gradient = coefficients @ kernel.gram - cross_product
    kkt_residual = torch.where(
        coefficients > 0.0,
        gradient,
        torch.minimum(gradient, torch.zeros_like(gradient)),
    )
    reconstruction = coefficients @ kernel.basis.T
    reconstruction_rmse = torch.sqrt(
        torch.mean((expression_tensor - reconstruction) ** 2, dim=1)
    )

    return DenseNNLSResult(
        coefficients=coefficients.detach().cpu().numpy().astype(np.float32, copy=False),
        reconstruction_rmse=(
            reconstruction_rmse.detach().cpu().numpy().astype(np.float32, copy=False)
        ),
        completed_iterations=completed_iterations,
        converged=converged,
        maximum_update=maximum_update,
        maximum_kkt_violation=float(torch.max(torch.abs(kkt_residual)).item()),
    )
