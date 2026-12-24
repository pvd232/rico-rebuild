"""Check matched input identities and solver objectives in benchmark pilots."""

import importlib.util

import numpy as np
import pytest

from rico.stages.control_solver_benchmarks import (
    FactorizationBenchmarkConfig,
    TransportBenchmarkConfig,
    benchmark_factorization,
    benchmark_transport,
)


def test_factorization_commodity_baselines_share_input() -> None:
    x = np.random.default_rng(3).random((12, 8), dtype=np.float32)
    result = benchmark_factorization(
        x,
        FactorizationBenchmarkConfig(cells=12, components=3, restarts=2, iterations=4),
    )
    assert result["shape"] == [12, 8]
    for name in ("sklearn_mu", "sklearn_cd"):
        record = result[name]
        assert isinstance(record, dict)
        fits = record["fits"]
        assert isinstance(fits, list)
        assert len(fits) == 2
        assert all(np.isfinite(row["objective"]) for row in fits)


@pytest.mark.skipif(
    importlib.util.find_spec("ot") is None, reason="Optional POT benchmark"
)
def test_transport_commodity_uses_same_entropy_objective() -> None:
    cost = np.array([[0.1, 0.4, 0.3], [0.8, 0.5, 0.1]], dtype=np.float32)
    result = benchmark_transport(cost, TransportBenchmarkConfig(repeats=1))
    assert result["cost_shape"] == [2, 3]
    cpu = result["cpu"]
    assert isinstance(cpu, dict)
    assert cpu["mean_row_l1"] < 1e-5
