"""Benchmark a fixed control-program decoder against SciPy NNLS."""

from __future__ import annotations

import os
import platform
from statistics import median
from time import perf_counter
from typing import Literal

import numpy as np
import scipy
import torch
from pydantic import Field
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.control_state import _load_program_bank
from rico.domain.matched_control_residuals import _load_control_state
from rico.files import open_binary, write_json_atomic
from rico.hashing import ordered_strings_sha256
from rico.solvers.nnls import prepare_dense_nnls, solve_dense_nnls


class NNLSBenchmarkConfig(BuildConfig):
    """Specify a fixed stratified sample and identical solver inputs."""

    device: Literal["cpu", "cuda"] = "cpu"
    cells_per_split: int = Field(default=256, gt=0)
    seed: int = 20261224
    repeats: int = Field(default=3, gt=0)
    threads: int = Field(default=1, gt=0)
    max_iterations: int = Field(default=1500, gt=0)
    tolerance: float = Field(default=1e-5, gt=0)


def _diagnostics(
    values: np.ndarray, basis: np.ndarray, coefficients: np.ndarray
) -> dict[str, float]:
    """Evaluate both solutions in the same float64 coordinates."""
    residual = coefficients.astype(np.float64) @ basis.astype(np.float64).T - values
    gradient = residual @ basis.astype(np.float64)
    violations = np.where(coefficients > 0, gradient, np.minimum(gradient, 0))
    return {
        "mean_rmse": float(np.sqrt(np.square(residual).mean(axis=1)).mean()),
        "max_kkt_violation": float(np.max(np.abs(violations))),
        "objective": float(0.5 * np.square(residual).sum()),
    }


def benchmark_nnls_solvers(
    values: np.ndarray,
    basis: np.ndarray,
    config: NNLSBenchmarkConfig,
    *,
    device: str = "cpu",
) -> dict[str, object]:
    """Compare fixed-basis projection at the same precision and record timings."""
    scipy_times: list[float] = []
    rico_times: list[float] = []
    exact = np.empty((len(values), basis.shape[1]), dtype=np.float64)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(config.threads)
    try:
        with threadpool_limits(limits=config.threads):
            # Warm a tiny independent problem outside the timed measurements.
            nnls(basis.astype(np.float64), values[0].astype(np.float64))
            for _ in range(config.repeats):
                started = perf_counter()
                decoder = basis.astype(np.float64)
                for index, row in enumerate(values):
                    exact[index] = nnls(
                        decoder, row.astype(np.float64), maxiter=config.max_iterations
                    )[0]
                scipy_times.append(perf_counter() - started)
            for _ in range(config.repeats):
                started = perf_counter()
                kernel = prepare_dense_nnls(basis, device=device)
                result = solve_dense_nnls(
                    values,
                    kernel,
                    max_iterations=config.max_iterations,
                    tolerance=config.tolerance,
                )
                if device == "cuda":
                    torch.cuda.synchronize()
                rico_times.append(perf_counter() - started)
    finally:
        torch.set_num_threads(original_threads)
    assert scipy_times and rico_times
    return {
        "sample_cells": len(values),
        "genes": basis.shape[0],
        "programs": basis.shape[1],
        "threads": config.threads,
        "scipy_seconds": scipy_times,
        "rico_seconds": rico_times,
        "scipy_median_seconds": median(scipy_times),
        "rico_median_seconds": median(rico_times),
        "scipy": _diagnostics(values, basis, exact),
        "rico": _diagnostics(values, basis, result.coefficients),
        "rico_converged": result.converged,
        "rico_completed_iterations": result.completed_iterations,
        "max_coefficient_difference": float(
            np.max(np.abs(exact - result.coefficients))
        ),
        "scipy_coefficients": exact,
        "rico_coefficients": result.coefficients,
    }


@build(config=NNLSBenchmarkConfig)
def benchmark_control_nnls(context: StageContext[NNLSBenchmarkConfig]) -> None:
    """Compare SciPy and RICO solvers on verified RPE1 control/FIT/TUNE rows."""
    bank = _load_program_bank(
        context.input_file("control_program_bank"),
        context.input_file("control_program_bank_metadata"),
    )
    state = _load_control_state(
        context.input_file("control_state"),
        context.input_file("control_state_metadata"),
    )
    if state.metadata.program_bank_sha256 != bank.metadata.programs_sha256:
        raise ValueError("Projection and benchmark decoder differ")
    if tuple(state.gene_ids) != bank.gene_ids:
        raise ValueError("Projection and benchmark gene axes differ")

    rng = np.random.default_rng(context.config.seed)
    selected = np.concatenate(
        [
            rng.choice(
                np.flatnonzero(state.split_labels == split),
                size=context.config.cells_per_split,
                replace=False,
            )
            for split in ("control", "fit", "tune")
        ]
    )
    ids = tuple(str(state.cell_ids[index]) for index in selected)
    with (
        open_binary(context.input_file("slim_atlas")) as stream,
        FastH5ADLoader(stream) as atlas,
    ):
        lookup = {str(name): index for index, name in enumerate(atlas.obs_names)}
        rows = np.asarray([lookup[name] for name in ids], dtype=np.int64)
        values = atlas.read_selected(row_idx=rows, gene_ids=bank.gene_ids).values

    report = benchmark_nnls_solvers(
        values, bank.programs, context.config, device=context.config.device
    )
    scipy_coefficients = np.asarray(report.pop("scipy_coefficients"))
    rico_coefficients = np.asarray(report.pop("rico_coefficients"))
    saved = state.coefficients[selected]
    report.update(
        {
            "mode": f"{context.config.device}_benchmark",
            "split_sample_cells": {
                split: context.config.cells_per_split
                for split in ("control", "fit", "tune")
            },
            "sample_cell_ids_sha256": ordered_strings_sha256(ids),
            "bank_digest": bank.metadata.programs_sha256,
            "scipy_vs_archived_gpu_max_coefficient_difference": float(
                np.max(np.abs(scipy_coefficients - saved))
            ),
            f"rico_{context.config.device}_vs_archived_gpu_max_coefficient_difference": float(
                np.max(np.abs(rico_coefficients - saved))
            ),
            "hardware": {
                "platform": platform.platform(),
                "logical_cpus": os.cpu_count(),
                "gpu": torch.cuda.get_device_name(0)
                if context.config.device == "cuda"
                else None,
            },
            "versions": {
                "scipy": scipy.__version__,
                "torch": str(torch.__version__),
                "numpy": np.__version__,
            },
            "timing_scope": "in-memory decoder preparation and solve; no data loading; SciPy warm-up on one row",
        }
    )
    write_json_atomic(context.outputs["results"], report)
