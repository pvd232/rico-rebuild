"""Prepare and solve dense nonnegative least-squares projections."""

from __future__ import annotations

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


@dataclass(frozen=True)
class DenseNNLSTensorResult:
    """Hold device-resident projections and scalar diagnostics."""

    coefficients: torch.Tensor
    reconstruction_rmse: torch.Tensor
    completed_iterations: int
    converged: torch.Tensor
    maximum_update: torch.Tensor
    maximum_kkt_violation: torch.Tensor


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
    result = solve_dense_nnls_tensor(
        expression_tensor,
        kernel,
        max_iterations=max_iterations,
        tolerance=tolerance,
    )
    return DenseNNLSResult(
        coefficients=(
            result.coefficients.detach().cpu().numpy().astype(np.float32, copy=False)
        ),
        reconstruction_rmse=(
            result.reconstruction_rmse.detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        ),
        completed_iterations=result.completed_iterations,
        converged=bool(result.converged.item()),
        maximum_update=float(result.maximum_update.item()),
        maximum_kkt_violation=float(result.maximum_kkt_violation.item()),
    )


def _projected_gradient_step(
    coefficients: torch.Tensor,
    cross_product: torch.Tensor,
    gram: torch.Tensor,
    step_size: torch.Tensor,
) -> torch.Tensor:
    """Apply one projected-gradient update without host synchronization."""
    gradient = coefficients @ gram - cross_product
    return torch.clamp_min(coefficients - step_size * gradient, 0.0)


def solve_dense_nnls_tensor(
    expression: torch.Tensor,
    kernel: DenseNNLSKernel,
    *,
    max_iterations: int,
    tolerance: float,
) -> DenseNNLSTensorResult:
    """Project one resident expression matrix using the fixed iteration budget."""
    if expression.ndim != 2:
        raise ValueError("NNLS expression must be two-dimensional")
    if expression.shape[1] != kernel.basis.shape[0]:
        raise ValueError("NNLS expression and basis gene axes differ")
    if expression.device != kernel.basis.device:
        raise ValueError("NNLS expression and basis must share one device")
    if expression.dtype != torch.float32:
        raise ValueError("NNLS expression must use float32")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")

    cross_product = expression @ kernel.basis
    coefficients = torch.relu(cross_product)
    maximum_update = torch.full(
        (), torch.inf, dtype=expression.dtype, device=expression.device
    )
    update = (
        torch.compile(_projected_gradient_step, fullgraph=True)
        if expression.device.type == "cuda"
        else _projected_gradient_step
    )
    for _ in range(max_iterations):
        previous = coefficients
        coefficients = update(
            coefficients,
            cross_product,
            kernel.gram,
            kernel.step_size,
        )
        maximum_update = (coefficients - previous).abs().amax()

    gradient = coefficients @ kernel.gram - cross_product
    kkt_residual = torch.where(
        coefficients > 0.0,
        gradient,
        torch.minimum(gradient, torch.zeros_like(gradient)),
    )
    squared_norm = expression.square().sum(dim=1)
    cross_term = (coefficients * cross_product).sum(dim=1)
    reconstruction_norm = ((coefficients @ kernel.gram) * coefficients).sum(dim=1)
    squared_error = torch.clamp_min(
        squared_norm - 2.0 * cross_term + reconstruction_norm,
        0.0,
    )
    return DenseNNLSTensorResult(
        coefficients=coefficients,
        reconstruction_rmse=torch.sqrt(squared_error / expression.shape[1]),
        completed_iterations=max_iterations,
        converged=maximum_update <= tolerance,
        maximum_update=maximum_update,
        maximum_kkt_violation=kkt_residual.abs().amax(),
    )
