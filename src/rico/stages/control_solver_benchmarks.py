"""Compare RICO control solvers against commodity implementations on matched inputs."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from statistics import median
from time import perf_counter

import numpy as np
import sklearn
import torch
from pydantic import Field
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.decomposition import non_negative_factorization
from threadpoolctl import threadpool_limits
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.config import MatchedControlTransportConfig
from rico.domain.control_programs import (
    ControlProgramBankMetadata,
    _update_programs,
    _update_usages,
    load_control_residuals,
)
from rico.domain.gene_panels import ControlProgramPanel
from rico.domain.matched_control_residuals import (
    _load_control_state,
    _pairwise_squared_distances,
    _sinkhorn_plan,
    _whiten_on_controls,
)
from rico.files import open_binary, write_json_atomic
from rico.hashing import typed_array_sha256
from rico.solvers.exact_kmeans import certify_kmeans, exact_kmeans


class FactorizationBenchmarkConfig(BuildConfig):
    """Fit the same nonnegative objective from identical initial factors."""

    cells: int = Field(default=11126, gt=0)
    components: int = Field(default=30, gt=0)
    restarts: int = Field(default=4, gt=0)
    iterations: int = Field(default=100, gt=0)
    seed: int = 9
    threads: int = Field(default=4, gt=0)


def _objective(
    x: np.ndarray, w: np.ndarray, h: np.ndarray, penalty: float
) -> dict[str, float]:
    residual = x.astype(np.float64) - w.astype(np.float64) @ h.astype(np.float64)
    squared = float(np.square(residual).sum())
    return {
        "objective": 0.5 * squared + penalty * float(h.astype(np.float64).sum()),
        "rmse": float(np.sqrt(squared / x.size)),
    }


@torch.no_grad()
def _torch_mu(
    x: torch.Tensor,
    w: torch.Tensor,
    h: torch.Tensor,
    iterations: int,
    update_h: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, float, float, float], torch.Tensor
    ],
    update_w: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, float, float, float], torch.Tensor
    ],
) -> tuple[torch.Tensor, torch.Tensor]:
    for _ in range(iterations):
        h = update_h(h, w, x, 1e-9, 10.0, 0.0)
        w = update_w(w, h, x, 1e-9, 0.0, 0.0)
        h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0).clamp_(1e-9, 1e4)
        w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).clamp_(1e-9, 1e4)
    return w, h


def benchmark_factorization(
    x: np.ndarray, config: FactorizationBenchmarkConfig
) -> dict[str, object]:
    """Separate matched CPU baselines from GPU batching and compilation gains."""
    rng = np.random.default_rng(config.seed)
    w0 = np.abs(
        rng.standard_normal(
            (config.restarts, len(x), config.components), dtype=np.float32
        )
    ) * np.float32(0.1)
    h0 = np.abs(
        rng.standard_normal(
            (config.restarts, config.components, x.shape[1]), dtype=np.float32
        )
    ) * np.float32(0.1)
    report: dict[str, object] = {
        "shape": list(x.shape),
        "input_sha256": typed_array_sha256(x),
        "initial_usage_sha256": typed_array_sha256(w0),
        "initial_program_sha256": typed_array_sha256(h0),
        "iterations": config.iterations,
        "restarts": config.restarts,
        "threads": config.threads,
        "regularization": {"alpha_W": 0.0, "alpha_H": 10.0 / len(x), "l1_ratio": 1.0},
        "sklearn_version": sklearn.__version__,
        "torch_version": str(torch.__version__),
    }

    with threadpool_limits(limits=config.threads):
        for solver in ("mu", "cd"):
            records = []
            started = perf_counter()
            fits = [
                non_negative_factorization(
                    x,
                    W=w.copy(),
                    H=h.copy(),
                    n_components=config.components,
                    init="custom",
                    solver=solver,
                    beta_loss="frobenius",
                    tol=0.0,
                    max_iter=config.iterations,
                    alpha_W=0.0,
                    alpha_H=10.0 / len(x),
                    l1_ratio=1.0,
                    random_state=config.seed,
                )
                for w, h in zip(w0, h0, strict=True)
            ]
            elapsed = perf_counter() - started
            for cpu_w, cpu_h, iterations in fits:
                records.append(
                    {
                        **_objective(
                            x,
                            np.asarray(cpu_w, dtype=np.float32),
                            np.asarray(cpu_h, dtype=np.float32),
                            10.0,
                        ),
                        "iterations": int(iterations),
                    }
                )
            report[f"sklearn_{solver}"] = {"seconds": elapsed, "fits": records}

    if not torch.cuda.is_available():
        return report

    x_gpu = torch.as_tensor(x, device="cuda")
    w_gpu = torch.as_tensor(w0, device="cuda")
    h_gpu = torch.as_tensor(h0, device="cuda")
    report["gpu"] = torch.cuda.get_device_name(0)
    compiled_h, compiled_w = (
        torch.compile(_update_programs),
        torch.compile(_update_usages),
    )
    for mode in ("sequential_eager", "batched_eager", "batched_compiled"):
        update_h = compiled_h if mode == "batched_compiled" else _update_programs
        update_w = compiled_w if mode == "batched_compiled" else _update_usages
        # Time the first full solve and then a second identical solve. Inputs
        # are already resident; compilation is included in the first solve.
        durations = []
        for _ in range(2):
            torch.cuda.synchronize()
            started = perf_counter()
            if mode == "sequential_eager":
                factors = [
                    _torch_mu(
                        x_gpu,
                        w_gpu[i : i + 1],
                        h_gpu[i : i + 1],
                        config.iterations,
                        update_h,
                        update_w,
                    )
                    for i in range(config.restarts)
                ]
                gpu_w = torch.cat([a for a, _ in factors])
                gpu_h = torch.cat([b for _, b in factors])
            else:
                gpu_w, gpu_h = _torch_mu(
                    x_gpu, w_gpu, h_gpu, config.iterations, update_h, update_w
                )
            torch.cuda.synchronize()
            durations.append(perf_counter() - started)
        report[mode] = {
            "first_seconds": durations[0],
            "second_seconds": durations[1],
            "fits": [
                _objective(x, a, b, 10.0)
                for a, b in zip(gpu_w.cpu().numpy(), gpu_h.cpu().numpy(), strict=True)
            ],
        }
    return report


def benchmark_consensus(
    candidates: np.ndarray, config: FactorizationBenchmarkConfig
) -> dict[str, object]:
    """Reuse the exact same archived candidate matrix and seeded centers."""
    rng = np.random.RandomState(config.seed)
    initializations = [
        kmeans_plusplus(
            candidates,
            n_clusters=config.components,
            random_state=int(rng.randint(0, 2**31 - 1)),
        )[0]
        for _ in range(10)
    ]
    report: dict[str, object] = {
        "candidate_sha256": typed_array_sha256(candidates),
        "shape": list(candidates.shape),
    }
    cpu = []
    gpu = []
    points = (
        torch.as_tensor(candidates, device="cuda")
        if torch.cuda.is_available()
        else None
    )
    for initial in initializations:
        with threadpool_limits(limits=config.threads):
            started = perf_counter()
            result = KMeans(
                n_clusters=config.components,
                init=initial,
                n_init=1,
                max_iter=300,
                tol=0.0,
            ).fit(candidates)
            elapsed = perf_counter() - started
        cpu.append(
            {
                "seconds": elapsed,
                "inertia": float(
                    np.square(
                        candidates.astype(np.float64)
                        - result.cluster_centers_[result.labels_].astype(np.float64)
                    ).sum()
                ),
                "iterations": int(result.n_iter_),
            }
        )
        if points is not None:
            initial_gpu = torch.as_tensor(initial, device="cuda")
            torch.cuda.synchronize()
            started = perf_counter()
            exact = exact_kmeans(points, initial_gpu)
            torch.cuda.synchronize()
            fit_seconds = perf_counter() - started
            started = perf_counter()
            certificate = certify_kmeans(points, exact)
            proof_seconds = perf_counter() - started
            labels, centers = exact.labels.cpu().numpy(), exact.centers.cpu().numpy()
            gpu.append(
                {
                    "fit_seconds": fit_seconds,
                    "certificate_seconds": proof_seconds,
                    "certificate_inertia": str(certificate),
                    "inertia": float(
                        np.square(
                            candidates.astype(np.float64)
                            - centers[labels].astype(np.float64)
                        ).sum()
                    ),
                    "iterations": exact.iterations,
                }
            )
    report["sklearn"] = cpu
    report["rico_exact"] = gpu
    return report


@build(config=FactorizationBenchmarkConfig)
def benchmark_control_factorization(
    context: StageContext[FactorizationBenchmarkConfig],
) -> None:
    """Measure NMF and consensus without modifying the verified control bank."""
    panel = ControlProgramPanel.model_validate_json(
        context.input_file("panel").read_bytes()
    )
    residuals = load_control_residuals(
        context.input_file("residuals"), context.input_file("metadata"), panel
    )
    if context.config.cells > len(residuals.residuals):
        raise ValueError("Benchmark sample exceeds the verified controls")
    x = residuals.residuals[: context.config.cells]
    metadata = ControlProgramBankMetadata.model_validate_json(
        context.input_file("control_program_bank_metadata").read_bytes()
    )
    with (
        open_binary(context.input_file("control_program_bank")) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        candidates = np.asarray(archive["programs_all"], dtype=np.float32)
    if typed_array_sha256(candidates) != metadata.programs_all_sha256:
        raise ValueError("Consensus candidates differ from the verified bank")
    report = {
        "factorization": benchmark_factorization(x, context.config),
        "consensus": benchmark_consensus(candidates, context.config),
    }
    write_json_atomic(context.outputs["results"], report)


class TransportBenchmarkConfig(BuildConfig):
    """Use one target perturbation and the identical control state cost matrix."""

    treated_cells: int = Field(default=128, gt=0)
    control_cells: int = Field(default=11126, gt=0)
    repeats: int = Field(default=3, gt=0)
    threads: int = Field(default=4, gt=0)
    transport: MatchedControlTransportConfig = MatchedControlTransportConfig()


def benchmark_transport(
    cost: np.ndarray, config: TransportBenchmarkConfig
) -> dict[str, object]:
    """Compare fixed-iteration entropy-regularized POT and RICO on one cost."""
    pot = importlib.import_module("ot")
    settings = config.transport
    a = np.full(cost.shape[0], 1.0 / cost.shape[0], dtype=np.float32)
    b = np.full(cost.shape[1], 1.0 / cost.shape[1], dtype=np.float32)
    report: dict[str, object] = {
        "cost_shape": list(cost.shape),
        "cost_sha256": typed_array_sha256(cost),
        "pot_version": pot.__version__,
        "config": settings.model_dump(mode="json"),
    }
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        matrix = torch.as_tensor(cost, device=device)
        a_tensor, b_tensor = (
            torch.as_tensor(a, device=device),
            torch.as_tensor(b, device=device),
        )
        times: dict[str, list[float]] = {"pot": [], "rico": []}
        with threadpool_limits(limits=config.threads):
            for _ in range(config.repeats):
                if device == "cuda":
                    torch.cuda.synchronize()
                started = perf_counter()
                p = pot.unbalanced.sinkhorn_knopp_unbalanced(
                    a_tensor if device == "cuda" else a,
                    b_tensor if device == "cuda" else b,
                    matrix * settings.cost_scale
                    if device == "cuda"
                    else cost * settings.cost_scale,
                    reg=settings.epsilon,
                    reg_m=settings.marginal_relaxation,
                    reg_type="entropy",
                    numItermax=settings.iterations,
                    stopThr=0.0,
                )
                if device == "cuda":
                    torch.cuda.synchronize()
                times["pot"].append(perf_counter() - started)
                started = perf_counter()
                r = _sinkhorn_plan(matrix, a_tensor, b_tensor, settings)
                if device == "cuda":
                    torch.cuda.synchronize()
                times["rico"].append(perf_counter() - started)
        p = p.detach().cpu().numpy() if isinstance(p, torch.Tensor) else np.asarray(p)
        r_numpy = r.plan.cpu().numpy()
        p_rows = p / np.maximum(p.sum(1, keepdims=True), 1e-30)
        r_rows = r_numpy / np.maximum(r_numpy.sum(1, keepdims=True), 1e-30)
        report[device] = {
            "seconds": times,
            "median_seconds": {name: median(v) for name, v in times.items()},
            "pot_mass": float(p.sum()),
            "rico_mass": float(r_numpy.sum()),
            "relative_plan_l1": float(
                np.abs(p - r_numpy).sum() / np.maximum(np.abs(p).sum(), 1e-30)
            ),
            "mean_row_l1": float(np.abs(p_rows - r_rows).sum(1).mean()),
            "rico_final_update": float(r.maximum_scaling_update.item()),
        }
    return report


@build(config=TransportBenchmarkConfig)
def benchmark_control_transport(
    context: StageContext[TransportBenchmarkConfig],
) -> None:
    """Make the same perturbation-local whitened control cost for all solvers."""
    state = _load_control_state(
        context.input_file("control_state"),
        context.input_file("control_state_metadata"),
    )
    control = state.coefficients[state.split_labels == "control"]
    if len(control) < context.config.control_cells:
        raise ValueError("Control benchmark exceeds available controls")
    control = control[: context.config.control_cells]
    fit = state.split_labels == "fit"
    names, counts = np.unique(state.perturbation_labels[fit], return_counts=True)
    eligible = names[counts >= context.config.treated_cells]
    if not len(eligible):
        raise ValueError("No FIT perturbation has the requested cell count")
    name = eligible[0]
    treated = state.coefficients[fit & (state.perturbation_labels == name)][
        : context.config.treated_cells
    ]
    joined = np.concatenate((control, treated))
    if context.config.transport.whiten:
        joined = _whiten_on_controls(
            joined,
            np.arange(len(joined)) < len(control),
            ridge=context.config.transport.whitening_ridge,
        )
    # Generate one cost on CPU and give its identical bytes to both backends.
    wc = torch.as_tensor(joined[: len(control)])
    wf = torch.as_tensor(joined[len(control) :])
    cost = (_pairwise_squared_distances(wf, wc) / treated.shape[1]).numpy()
    report = benchmark_transport(cost, context.config)
    report["perturbation"] = str(name)
    report["control_state_sha256"] = state.metadata.coefficients_sha256
    write_json_atomic(context.outputs["results"], report)
