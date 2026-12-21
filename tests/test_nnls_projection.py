"""Compare device-resident projections to an independent least-squares solver."""

import numpy as np
import pytest
import torch
from scipy.optimize import nnls

from rico.solvers.nnls import prepare_dense_nnls, solve_dense_nnls


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
        ),
    ],
)
def test_nonnegative_projection_and_final_diagnostics(device: str) -> None:
    bank = np.array([[1.0, 0.25], [0.25, 1.0], [0.25, 0.25]], dtype=np.float32)
    cells = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.2, 0.8, 0.3]], dtype=np.float32
    )
    kernel = prepare_dense_nnls(bank, device=device)
    fit = solve_dense_nnls(cells, kernel, max_iterations=100, tolerance=1e-5)
    expected = np.stack(
        [nnls(bank.astype(float), row.astype(float))[0] for row in cells]
    )
    np.testing.assert_allclose(fit.coefficients, expected, atol=1e-6)
    residual = fit.coefficients.astype(float) @ bank.T - cells
    np.testing.assert_allclose(
        fit.reconstruction_rmse, np.sqrt(np.mean(residual**2, axis=1)), atol=1e-7
    )
    assert fit.completed_iterations == 100 and fit.converged
    assert fit.maximum_update <= 1e-5 and fit.maximum_kkt_violation <= 1e-5
    early = solve_dense_nnls(cells, kernel, max_iterations=1, tolerance=1e-8)
    assert not early.converged and early.maximum_update > 1e-8
