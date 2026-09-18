"""Build response programs from matched-control perturbation residuals."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from rico.config import ResponseProgramBankConfig
from rico.domain.k562.control_programs import write_deterministic_npz
from rico.domain.k562.gene_panels import ResponseProgramPanel
from rico.domain.k562.transport_residuals import MatchedControlResidualMetadata
from rico.files import write_bytes_atomic
from rico.hashing import ordered_strings_sha256, typed_array_sha256
from rico.serialization import model_json_bytes
from rico.solvers.nnls import prepare_dense_nnls, solve_dense_nnls


class ResponseProgramSolverDiagnostics(BaseModel):
    """Record numerical and runtime diagnostics for response-program fitting."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["sparse_signed_svd_gpu_nnls"] = "sparse_signed_svd_gpu_nnls"
    initialization: Literal["signed_svd"] = "signed_svd"
    coefficient_solver: Literal["projected_gradient_nnls"] = "projected_gradient_nnls"
    component_count: int = Field(gt=0)
    coefficient_max_iterations: int = Field(gt=0)
    coefficient_tolerance: float = Field(gt=0.0)
    maximum_completed_iterations: int = Field(gt=0)
    converged: bool
    maximum_coefficient_update: float = Field(ge=0.0)
    maximum_kkt_violation: float = Field(ge=0.0)
    sparsity_weight: float = Field(ge=0.0)
    program_sparsity: float = Field(ge=0.0, le=1.0)
    coefficient_sparsity: float = Field(ge=0.0, le=1.0)
    minimum_program_support: int = Field(gt=0)
    maximum_program_redundancy: float = Field(ge=0.0, le=1.0)
    minimum_relative_singular_gap: float = Field(ge=0.0)
    mean_reconstruction_rmse: float = Field(ge=0.0)
    maximum_reconstruction_rmse: float = Field(ge=0.0)
    batch_rows: int = Field(gt=0)
    batch_count: int = Field(gt=0)
    device: str = Field(min_length=1)
    precision: Literal["float32"] = "float32"
    input_transfer_count: int = Field(gt=0)
    input_transfer_bytes: int = Field(gt=0)
    peak_device_memory_bytes: int = Field(ge=0)
    elapsed_seconds: float = Field(gt=0.0)


class ResponseProgramBankMetadata(BaseModel):
    """Bind a response-program bank to its ordered source axes and outputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    expression_surface: Literal["matched_control_residual"] = "matched_control_residual"
    immediate_early_gene_policy: Literal["retain_complete_response_axis"] = (
        "retain_complete_response_axis"
    )
    perturbation_count: int = Field(gt=0)
    fit_perturbation_count: int = Field(gt=0)
    tune_perturbation_count: int = Field(gt=0)
    response_gene_count: int = Field(gt=0)
    component_count: int = Field(gt=0)
    immediate_early_gene_count: int = Field(ge=0)
    perturbation_labels_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_labels_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    response_gene_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_residuals_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    programs_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    coefficients_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reconstruction_rmse_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    solver: ResponseProgramSolverDiagnostics


@dataclass(frozen=True)
class ResponseProgramBank:
    """Hold response programs, coefficients, axes, errors, and metadata."""

    programs: np.ndarray
    coefficients: np.ndarray
    reconstruction_rmse: np.ndarray
    perturbation_labels: np.ndarray
    split_labels: np.ndarray
    response_gene_ids: np.ndarray
    metadata: ResponseProgramBankMetadata


@dataclass(frozen=True)
class _ResidualSurface:
    """Hold validated perturbation-level residuals and their ordered axes."""

    residuals: np.ndarray
    perturbation_labels: np.ndarray
    split_labels: np.ndarray
    response_gene_ids: np.ndarray
    metadata: MatchedControlResidualMetadata


@dataclass(frozen=True)
class _LoadedResidualArchive:
    """Hold arrays read from one matched-control residual archive."""

    residuals: np.ndarray
    treated_means: np.ndarray
    matched_control_means: np.ndarray
    perturbation_labels: np.ndarray
    split_labels: np.ndarray
    response_gene_ids: np.ndarray


@dataclass(frozen=True)
class _ProgramFit:
    """Hold fitted program arrays and aggregate solver diagnostics."""

    programs: np.ndarray
    coefficients: np.ndarray
    reconstruction_rmse: np.ndarray
    singular_values: np.ndarray
    maximum_completed_iterations: int
    converged: bool
    maximum_coefficient_update: float
    maximum_kkt_violation: float
    batch_count: int
    input_transfer_count: int
    input_transfer_bytes: int
    peak_device_memory_bytes: int
    elapsed_seconds: float


def _read_residual_archive(path: Path) -> _LoadedResidualArchive:
    """Read the exact arrays required from a matched-control archive."""

    required = {
        "perturbation_labels",
        "split_labels",
        "response_gene_ids",
        "treated_means",
        "matched_control_means",
        "residuals",
        "transport_mass",
        "transport_cost",
        "row_marginal_error",
        "column_marginal_error",
        "residual_cell_ids",
        "residual_cell_perturbation_labels",
        "residual_cell_split_labels",
    }
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != required:
            raise ValueError("matched-control archive has an unexpected schema")
        return _LoadedResidualArchive(
            residuals=np.asarray(
                archive["residuals"],
                dtype=np.float32,
                order="C",
            ),
            treated_means=np.asarray(
                archive["treated_means"],
                dtype=np.float32,
                order="C",
            ),
            matched_control_means=np.asarray(
                archive["matched_control_means"],
                dtype=np.float32,
                order="C",
            ),
            perturbation_labels=np.asarray(archive["perturbation_labels"]).astype(str),
            split_labels=np.asarray(archive["split_labels"]).astype(str),
            response_gene_ids=np.asarray(archive["response_gene_ids"]).astype(str),
        )


def _validate_residual_shapes(
    archive: _LoadedResidualArchive,
    metadata: MatchedControlResidualMetadata,
    config: ResponseProgramBankConfig,
) -> None:
    """Require residual arrays to match their declared dimensions."""

    expected_shape = (
        metadata.perturbation_count,
        metadata.response_gene_count,
    )
    if archive.residuals.shape != expected_shape:
        raise ValueError("response residual shape differs from metadata")
    if archive.treated_means.shape != expected_shape:
        raise ValueError("treated-mean shape differs from metadata")
    if archive.matched_control_means.shape != expected_shape:
        raise ValueError("matched-control shape differs from metadata")
    if archive.perturbation_labels.shape != (metadata.perturbation_count,):
        raise ValueError("perturbation axis differs from metadata")
    if archive.split_labels.shape != (metadata.perturbation_count,):
        raise ValueError("split axis differs from metadata")
    if archive.response_gene_ids.shape != (metadata.response_gene_count,):
        raise ValueError("response-gene axis differs from metadata")
    if metadata.response_gene_count != config.expected_gene_count:
        raise ValueError("response surface does not contain 5,000 genes")


def _validate_residual_values(
    archive: _LoadedResidualArchive,
) -> None:
    """Require finite fit/tune residuals equal treated minus matched control."""

    if set(archive.split_labels.tolist()) != {"fit", "tune"}:
        raise ValueError("response programs may consume only fit and tune rows")
    if not np.isfinite(archive.residuals).all():
        raise ValueError("response residuals must be finite")
    if not np.allclose(
        archive.residuals,
        archive.treated_means - archive.matched_control_means,
        rtol=1.0e-6,
        atol=1.0e-6,
    ):
        raise ValueError("response residuals differ from treated minus matched control")


def _validate_residual_identity(
    archive: _LoadedResidualArchive,
    metadata: MatchedControlResidualMetadata,
    panel: ResponseProgramPanel,
    config: ResponseProgramBankConfig,
) -> None:
    """Require the residual, panel, and metadata gene identities to agree."""

    if panel.source_gene_count != config.expected_gene_count:
        raise ValueError("response panel does not contain 5,000 genes")

    panel_gene_ids = tuple(gene.ensembl_gene_id for gene in panel.genes)
    loaded_gene_ids = tuple(archive.response_gene_ids.tolist())
    if loaded_gene_ids != panel_gene_ids:
        raise ValueError("response residual and panel gene axes differ")
    if typed_array_sha256(archive.residuals) != metadata.residuals_sha256:
        raise ValueError("response residual digest changed")
    if (
        ordered_strings_sha256(tuple(archive.perturbation_labels.tolist()))
        != metadata.perturbation_labels_sha256
    ):
        raise ValueError("response perturbation order changed")
    if (
        ordered_strings_sha256(tuple(archive.split_labels.tolist()))
        != metadata.split_labels_sha256
    ):
        raise ValueError("response split order changed")
    if ordered_strings_sha256(loaded_gene_ids) != metadata.response_gene_ids_sha256:
        raise ValueError("response gene order changed")
    if panel.gene_ids_sha256 != metadata.response_gene_ids_sha256:
        raise ValueError("response panel digest differs from residual metadata")


def _load_residual_surface(
    residuals_path: Path,
    metadata_path: Path,
    panel_path: Path,
    config: ResponseProgramBankConfig,
) -> tuple[_ResidualSurface, ResponseProgramPanel]:
    """Load and validate the perturbation-level response surface."""

    metadata = MatchedControlResidualMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )
    panel = ResponseProgramPanel.model_validate_json(
        panel_path.read_text(encoding="utf-8")
    )
    archive = _read_residual_archive(residuals_path)

    _validate_residual_shapes(archive, metadata, config)
    _validate_residual_values(archive)
    _validate_residual_identity(archive, metadata, panel, config)

    return (
        _ResidualSurface(
            residuals=archive.residuals,
            perturbation_labels=archive.perturbation_labels,
            split_labels=archive.split_labels,
            response_gene_ids=archive.response_gene_ids,
            metadata=metadata,
        ),
        panel,
    )


def _fit_sparse_signed_svd(
    residuals: np.ndarray,
    config: ResponseProgramBankConfig,
    *,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive signed sparse response programs from leading SVD vectors."""

    execution_device = torch.device(device)
    if execution_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    values = torch.as_tensor(
        residuals,
        dtype=torch.float32,
        device=execution_device,
    )
    available_rank = min(values.shape)
    if config.component_count >= available_rank:
        raise ValueError("response-program rank must be below the residual rank")

    _, singular_values, right_vectors = torch.linalg.svd(
        values,
        full_matrices=False,
    )
    programs = right_vectors[: config.component_count].T.contiguous()
    programs = torch.sign(programs) * torch.clamp(
        torch.abs(programs) - config.sparsity_weight,
        min=0.0,
    )

    maxima = torch.argmax(torch.abs(programs), dim=0)
    component_indices = torch.arange(
        config.component_count,
        device=execution_device,
    )
    signs = torch.sign(programs[maxima, component_indices])
    signs = torch.where(signs == 0.0, torch.ones_like(signs), signs)
    programs = programs * signs

    norms = torch.linalg.vector_norm(programs, dim=0, keepdim=True)
    if bool(torch.any(norms <= 1.0e-8).item()):
        raise ValueError("sparsity threshold removed an entire response program")
    programs = programs / norms

    return (
        programs.detach().cpu().numpy().astype(np.float32, copy=False),
        singular_values[: config.component_count + 1]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32, copy=False),
    )


def _project_response_coefficients(
    residuals: np.ndarray,
    programs: np.ndarray,
    config: ResponseProgramBankConfig,
    *,
    device: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    int,
    bool,
    float,
    float,
    int,
]:
    """Project residual rows onto programs with batched nonnegative least squares."""

    kernel = prepare_dense_nnls(programs, device=device)
    coefficient_chunks: list[np.ndarray] = []
    rmse_chunks: list[np.ndarray] = []
    maximum_completed_iterations = 0
    converged = True
    maximum_update = 0.0
    maximum_kkt_violation = 0.0

    for start in range(0, residuals.shape[0], config.batch_rows):
        stop = min(start + config.batch_rows, residuals.shape[0])
        result = solve_dense_nnls(
            residuals[start:stop],
            kernel,
            max_iterations=config.coefficient_max_iterations,
            tolerance=config.coefficient_tolerance,
        )
        coefficient_chunks.append(result.coefficients)
        rmse_chunks.append(result.reconstruction_rmse)
        maximum_completed_iterations = max(
            maximum_completed_iterations,
            result.completed_iterations,
        )
        converged = converged and result.converged
        maximum_update = max(maximum_update, result.maximum_update)
        maximum_kkt_violation = max(
            maximum_kkt_violation,
            result.maximum_kkt_violation,
        )

    return (
        np.concatenate(coefficient_chunks, axis=0),
        np.concatenate(rmse_chunks, axis=0),
        maximum_completed_iterations,
        converged,
        maximum_update,
        maximum_kkt_violation,
        len(coefficient_chunks),
    )


def _fit_response_programs(
    residuals: np.ndarray,
    config: ResponseProgramBankConfig,
    *,
    device: str,
) -> _ProgramFit:
    """Fit response programs, coefficients, and execution diagnostics."""

    execution_device = torch.device(device)
    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
        torch.cuda.reset_peak_memory_stats(execution_device)

    started_at = perf_counter()
    programs, singular_values = _fit_sparse_signed_svd(
        residuals,
        config,
        device=device,
    )
    (
        coefficients,
        reconstruction_rmse,
        maximum_completed_iterations,
        converged,
        maximum_update,
        maximum_kkt_violation,
        batch_count,
    ) = _project_response_coefficients(
        residuals,
        programs,
        config,
        device=device,
    )

    if not np.isfinite(programs).all():
        raise ValueError("response programs must be finite")
    if not np.isfinite(coefficients).all() or (coefficients < 0.0).any():
        raise ValueError("response coefficients must be finite and nonnegative")
    if not np.isfinite(reconstruction_rmse).all():
        raise ValueError("response reconstruction errors must be finite")

    peak_memory = 0
    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
        peak_memory = int(torch.cuda.max_memory_allocated(execution_device))

    return _ProgramFit(
        programs=programs,
        coefficients=coefficients,
        reconstruction_rmse=reconstruction_rmse,
        singular_values=singular_values,
        maximum_completed_iterations=maximum_completed_iterations,
        converged=converged,
        maximum_coefficient_update=maximum_update,
        maximum_kkt_violation=maximum_kkt_violation,
        batch_count=batch_count,
        input_transfer_count=batch_count + 2,
        input_transfer_bytes=(int(residuals.nbytes * 2) + int(programs.nbytes)),
        peak_device_memory_bytes=peak_memory,
        elapsed_seconds=perf_counter() - started_at,
    )


def _maximum_program_redundancy(programs: np.ndarray) -> float:
    """Return the largest absolute cosine similarity between two programs."""

    normalized = programs / np.maximum(
        np.linalg.norm(programs, axis=0, keepdims=True),
        1.0e-8,
    )
    similarities = np.abs(normalized.T @ normalized)
    np.fill_diagonal(similarities, 0.0)
    return float(similarities.max())


def _minimum_relative_singular_gap(values: np.ndarray) -> float:
    """Return the smallest adjacent singular-value gap relative to its leader."""

    denominators = np.maximum(values[:-1], 1.0e-8)
    gaps = (values[:-1] - values[1:]) / denominators
    return float(np.maximum(gaps, 0.0).min())


def build_response_program_bank(
    residuals_path: Path,
    residuals_metadata_path: Path,
    panel_path: Path,
    config: ResponseProgramBankConfig,
    *,
    device: str = "cuda",
) -> ResponseProgramBank:
    """Build a response-program bank from validated matched-control residuals."""

    surface, panel = _load_residual_surface(
        residuals_path,
        residuals_metadata_path,
        panel_path,
        config,
    )
    fit = _fit_response_programs(
        surface.residuals,
        config,
        device=device,
    )

    support = np.count_nonzero(
        np.abs(fit.programs) > 1.0e-8,
        axis=0,
    )
    diagnostics = ResponseProgramSolverDiagnostics(
        component_count=config.component_count,
        coefficient_max_iterations=config.coefficient_max_iterations,
        coefficient_tolerance=config.coefficient_tolerance,
        maximum_completed_iterations=fit.maximum_completed_iterations,
        converged=fit.converged,
        maximum_coefficient_update=fit.maximum_coefficient_update,
        maximum_kkt_violation=fit.maximum_kkt_violation,
        sparsity_weight=config.sparsity_weight,
        program_sparsity=float(np.mean(np.abs(fit.programs) <= 1.0e-8)),
        coefficient_sparsity=float(np.mean(np.abs(fit.coefficients) <= 1.0e-8)),
        minimum_program_support=int(support.min()),
        maximum_program_redundancy=_maximum_program_redundancy(fit.programs),
        minimum_relative_singular_gap=_minimum_relative_singular_gap(
            fit.singular_values
        ),
        mean_reconstruction_rmse=float(fit.reconstruction_rmse.mean()),
        maximum_reconstruction_rmse=float(fit.reconstruction_rmse.max()),
        batch_rows=config.batch_rows,
        batch_count=fit.batch_count,
        device=device,
        input_transfer_count=fit.input_transfer_count,
        input_transfer_bytes=fit.input_transfer_bytes,
        peak_device_memory_bytes=fit.peak_device_memory_bytes,
        elapsed_seconds=fit.elapsed_seconds,
    )
    metadata = ResponseProgramBankMetadata(
        perturbation_count=surface.metadata.perturbation_count,
        fit_perturbation_count=surface.metadata.fit_perturbation_count,
        tune_perturbation_count=surface.metadata.tune_perturbation_count,
        response_gene_count=surface.metadata.response_gene_count,
        component_count=config.component_count,
        immediate_early_gene_count=len(panel.core_immediate_early_genes_present),
        perturbation_labels_sha256=(surface.metadata.perturbation_labels_sha256),
        split_labels_sha256=surface.metadata.split_labels_sha256,
        response_gene_ids_sha256=surface.metadata.response_gene_ids_sha256,
        source_residuals_sha256=surface.metadata.residuals_sha256,
        programs_sha256=typed_array_sha256(fit.programs),
        coefficients_sha256=typed_array_sha256(fit.coefficients),
        reconstruction_rmse_sha256=typed_array_sha256(fit.reconstruction_rmse),
        solver=diagnostics,
    )
    return ResponseProgramBank(
        programs=fit.programs,
        coefficients=fit.coefficients,
        reconstruction_rmse=fit.reconstruction_rmse,
        perturbation_labels=surface.perturbation_labels,
        split_labels=surface.split_labels,
        response_gene_ids=surface.response_gene_ids,
        metadata=metadata,
    )


def write_response_program_bank(
    destination: Path,
    metadata_destination: Path,
    bank: ResponseProgramBank,
) -> None:
    """Write response-program arrays and metadata deterministically."""

    write_deterministic_npz(
        destination,
        programs=bank.programs,
        coefficients=bank.coefficients,
        reconstruction_rmse=bank.reconstruction_rmse,
        perturbation_labels=bank.perturbation_labels,
        split_labels=bank.split_labels,
        response_gene_ids=bank.response_gene_ids,
    )
    write_bytes_atomic(
        metadata_destination,
        model_json_bytes(bank.metadata),
    )
