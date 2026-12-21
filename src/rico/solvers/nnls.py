"""Prepare and solve dense nonnegative least-squares projections."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np
import torch


@dataclass(frozen=True)
class DenseNNLSKernel:
    """Hold a device-resident basis, Gram matrix, and stable step size."""

    basis: torch.Tensor
    gram: torch.Tensor
    step_size: torch.Tensor
    momentum: torch.Tensor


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
    """Cache a features × programs decoder D and its Gram matrix.

    Each column is a control program. The input genes must follow the same
    order as the rows of the decoder. Reuse the Gram matrix across batches.
    """

    matrix = np.asarray(basis, dtype=np.float32, order="C")
    if matrix.ndim != 2:
        raise ValueError("NNLS basis must be two-dimensional")
    if 0 in matrix.shape:
        raise ValueError("NNLS requires at least one feature and one program")
    if not np.isfinite(matrix).all():
        raise ValueError("NNLS basis must be finite")

    execution_device = torch.device(device)
    if execution_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    basis_tensor = torch.tensor(
        matrix,
        dtype=torch.float64,
        device=execution_device,
    )
    gram = basis_tensor.T @ basis_tensor
    if not torch.isfinite(gram).all().item():
        raise ValueError("NNLS Gram matrix overflowed")
    # The eigenvalues bound the curvature of the quadratic loss. Use
    # ordinary projected descent when the columns are numerically dependent.
    eigenvalues = torch.linalg.eigvalsh(gram)
    spectral_norm = eigenvalues[-1]
    if (
        spectral_norm.item() <= 0.0
        or not torch.isfinite(spectral_norm.reciprocal()).item()
    ):
        raise ValueError("NNLS basis has zero spectral norm")

    ratio = (eigenvalues[0].clamp_min(0) / spectral_norm).sqrt()
    momentum = torch.where(
        ratio > math.sqrt(torch.finfo(gram.dtype).eps), (1 - ratio) / (1 + ratio), 0.0
    )
    return DenseNNLSKernel(
        basis=basis_tensor,
        gram=gram,
        step_size=torch.reciprocal(spectral_norm),
        momentum=momentum,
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
    previous: torch.Tensor,
    momentum: torch.Tensor,
    cross_product: torch.Tensor,
    gram: torch.Tensor,
    step_size: torch.Tensor,
) -> torch.Tensor:
    """Apply one projected-gradient update without host synchronization."""
    extrapolated = coefficients + momentum * (coefficients - previous)
    gradient = extrapolated @ gram - cross_product
    return torch.clamp_min(extrapolated - step_size * gradient, 0.0)


@cache
def _compiled_step() -> Callable[..., torch.Tensor]:
    """Reuse the compiled update across batches and ablation arms."""
    return torch.compile(_projected_gradient_step, fullgraph=True)


def _check_solution(
    expression: torch.Tensor, basis: torch.Tensor, coefficients: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recompute RMSE and KKT violation from the actual residual in float64.

    Fixed row blocks bound scratch storage. Direct subtraction avoids
    cancellation in the squared-norm identity. At zero only negative gradients
    violate feasibility of the dual. Positive coordinates require stationarity.
    """
    decoder = basis.double()
    errors = []
    maxima = []
    for start in range(0, expression.shape[0], 4096):
        h = coefficients[start : start + 4096].double()
        residual = h @ decoder.T - expression[start : start + 4096].double()
        gradient = residual @ decoder
        violations = torch.where(h > 0, gradient, gradient.clamp_max(0))
        maxima.append(violations.abs().amax())
        errors.append(residual.square().mean(dim=1).sqrt())
    return torch.cat(errors).float(), torch.stack(maxima).amax()


@torch.no_grad()
def solve_dense_nnls_tensor(
    expression: torch.Tensor,
    kernel: DenseNNLSKernel,
    *,
    max_iterations: int,
    tolerance: float,
) -> DenseNNLSTensorResult:
    """Project cells × features onto a fixed decoder, returning cells × programs.

    Nesterov acceleration uses the two extreme Gram eigenvalues. Internal
    arithmetic is binary64. The returned coefficients and RMSE are binary32.
    The caller selects eligible cells. The fixed budget avoids host reads
    inside the loop. Convergence requires both the last absolute coefficient
    update and the maximum absolute KKT residual to meet tolerance. Inspect
    both scales when choosing tolerance for a new feature representation.
    """
    if expression.ndim != 2:
        raise ValueError("NNLS expression must be two-dimensional")
    if expression.shape[1] != kernel.basis.shape[0]:
        raise ValueError("NNLS expression and basis gene axes differ")
    if expression.device != kernel.basis.device:
        raise ValueError("NNLS expression and basis must share one device")
    if expression.dtype != torch.float32:
        raise ValueError("NNLS expression must use float32")
    if expression.shape[0] == 0 or not torch.isfinite(expression).all().item():
        raise ValueError("NNLS requires finite, nonempty cell batches")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be positive")

    # Convert only the current input block. The iterative state scales
    # with the number of programs, independently of the feature count.
    cross_product = torch.cat(
        [block.double() @ kernel.basis for block in expression.split(4096)]
    )
    coefficients = torch.relu(cross_product)
    update = _compiled_step() if expression.is_cuda else _projected_gradient_step
    previous = coefficients
    for _ in range(max_iterations):
        previous, coefficients = (
            coefficients,
            update(
                coefficients,
                previous,
                kernel.momentum,
                cross_product,
                kernel.gram,
                kernel.step_size,
            ),
        )
    # Only the last update is observed. All earlier reductions were discarded.
    maximum_update = (coefficients - previous).abs().amax()
    # Verify the returned binary32 values, including the last rounding.
    coefficients = coefficients.float()
    rmse, violation = _check_solution(expression, kernel.basis, coefficients)
    if not (torch.isfinite(rmse).all() & torch.isfinite(violation)).item():
        raise FloatingPointError("NNLS produced nonfinite diagnostics")
    return DenseNNLSTensorResult(
        coefficients=coefficients,
        reconstruction_rmse=rmse,
        completed_iterations=max_iterations,
        converged=(maximum_update <= tolerance) & (violation <= tolerance),
        maximum_update=maximum_update,
        maximum_kkt_violation=violation,
    )
