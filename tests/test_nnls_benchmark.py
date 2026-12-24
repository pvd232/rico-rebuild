"""Check the systems benchmark compares the same mathematical objective."""

import numpy as np

from rico.stages.nnls_benchmark import NNLSBenchmarkConfig, benchmark_nnls_solvers


def test_nnls_benchmark_uses_identical_decoder_and_observations() -> None:
    basis = np.array([[1.0, 0.25], [0.25, 1.0], [0.25, 0.25]], dtype=np.float32)
    values = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.2, 0.8, 0.3]], dtype=np.float32
    )
    result = benchmark_nnls_solvers(
        values, basis, NNLSBenchmarkConfig(repeats=1, max_iterations=100)
    )
    np.testing.assert_allclose(
        np.asarray(result["rico_coefficients"]),
        np.asarray(result["scipy_coefficients"]),
        atol=1e-6,
    )
    assert result["sample_cells"] == len(values)
    assert result["rico_converged"] is True
    difference = result["max_coefficient_difference"]
    assert isinstance(difference, float) and difference <= 1e-6
    for name in ("scipy_seconds", "rico_seconds"):
        durations = result[name]
        assert isinstance(durations, list) and len(durations) == 1
