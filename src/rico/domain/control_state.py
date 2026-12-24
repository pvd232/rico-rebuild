"""Project canonical K562 cells onto the ordered control-program bank."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal, Self

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rico.config import ControlStateProjectionConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.atlas import SlimAtlasMetadata, read_slim_atlas_metadata
from rico.domain.control_adjustment import (
    ControlAdjustmentBinding,
    apply_control_adjustment,
)
from rico.domain.control_programs import (
    ControlProgramBankMetadata,
    _ieg_score,
    write_deterministic_npz,
)
from rico.files import BinaryInput, FileSource, open_binary, write_bytes_atomic
from rico.hashing import ordered_strings_sha256, typed_array_sha256
from rico.serialization import model_json_bytes
from rico.solvers.nnls import (
    DenseNNLSKernel,
    prepare_dense_nnls,
    solve_dense_nnls_tensor,
)

CANONICAL_EXPRESSION_SURFACE = "log1p_cp10k"
CANONICAL_TARGET_SUM = 10_000.0


class ControlStateRecord(BaseModel):
    """Make persisted control-state records immutable and reject unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PerturbationSplitOrder(ControlStateRecord):
    """Bind each perturbation to exactly one ordered benchmark split."""

    source_surface_npz: str | None = Field(
        default=None,
        min_length=1,
        description="Historical MANTRA surface path recorded by the source manifest.",
    )
    fit: tuple[str, ...] = Field(
        min_length=1,
        description="Ordered perturbations whose response rows may train the model.",
    )
    tune: tuple[str, ...] = Field(
        min_length=1,
        description="Ordered perturbations available for model selection.",
    )
    hold: tuple[str, ...] = Field(
        min_length=1,
        description="Ordered perturbations reserved from response reconstruction.",
    )

    @model_validator(mode="after")
    def validate_partition(self) -> Self:
        """Require unique, disjoint perturbation names across all three splits."""
        split_values = {
            "fit": self.fit,
            "tune": self.tune,
            "hold": self.hold,
        }
        for name, values in split_values.items():
            if len(set(values)) != len(values):
                raise ValueError(f"{name} perturbations must be unique")
            if any(not value or value != value.strip() for value in values):
                raise ValueError(f"{name} perturbations must be non-empty and unpadded")

        for left, right in (("fit", "tune"), ("fit", "hold"), ("tune", "hold")):
            overlap = set(split_values[left]).intersection(split_values[right])
            if overlap:
                raise ValueError(
                    f"{left} and {right} perturbations overlap: {sorted(overlap)[:8]}"
                )
        return self

    @property
    def projected_perturbations(self) -> tuple[str, ...]:
        """Return fit then tune perturbations in their declared model order."""
        return self.fit + self.tune


class ControlStateSolverDiagnostics(ControlStateRecord):
    """Record the numerical work performed by the NNLS projection."""

    method: Literal[
        "projected_gradient_nnls", "accelerated_projected_gradient_nnls"
    ] = "projected_gradient_nnls"
    initialization: Literal["relu_expression_times_programs"] = (
        "relu_expression_times_programs"
    )
    max_iterations: int = Field(
        gt=0,
        description="Maximum projected-gradient iterations allowed per batch.",
    )
    completed_iterations: int = Field(
        gt=0,
        description="Largest iteration count completed by any batch.",
    )
    tolerance: float = Field(
        gt=0.0,
        description="Tolerance for both the final coefficient update and the KKT residual.",
    )
    step_size: float = Field(
        gt=0.0,
        description="Inverse spectral norm of the program Gram matrix.",
    )
    converged: bool = Field(
        description="Whether every batch met both final convergence criteria.",
    )
    maximum_coefficient_update: float = Field(
        ge=0.0,
        description="Largest final coefficient change across projected batches.",
    )
    maximum_kkt_violation: float = Field(
        ge=0.0,
        description="Largest final nonnegative least-squares KKT violation.",
    )
    mean_reconstruction_rmse: float = Field(
        ge=0.0,
        description="Mean per-cell reconstruction RMSE on the program gene axis.",
    )
    maximum_reconstruction_rmse: float = Field(
        ge=0.0,
        description="Largest per-cell reconstruction RMSE.",
    )
    device: str = Field(
        min_length=1,
        description="Torch device that performed the projection.",
    )
    precision: Literal["float32", "float64_iterations_float32_output"] = "float32"
    input_transfer_count: int = Field(
        ge=0,
        description="Expression batches transferred from host to the device.",
    )
    input_transfer_bytes: int = Field(
        ge=0,
        description="Expression bytes transferred from host to the device.",
    )
    peak_device_memory_bytes: int = Field(
        ge=0,
        description="Peak allocated CUDA memory during projection.",
    )
    elapsed_seconds: float = Field(
        gt=0.0,
        description="Wall-clock seconds spent projecting all selected cells.",
    )


class ControlStateMetadata(ControlStateRecord):
    """Bind control coefficients to their source axes and solver execution."""

    schema_version: Literal[1] = 1
    expression_surface: Literal["log1p_cp10k", "control_adjusted_log1p_cp10k"] = (
        "log1p_cp10k"
    )
    adjustment_transform_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="Identity of an explicitly applied control-fitted covariate transform.",
    )
    control_label: str = Field(
        description="Perturbation label identifying projected control cells."
    )
    cell_count: int = Field(
        gt=0,
        description="Total projected control, fit, and tune cells.",
    )
    gene_count: int = Field(
        gt=0,
        description="Ordered genes consumed by the control-program bank.",
    )
    component_count: int = Field(
        gt=0,
        description="Ordered nonnegative control-program coordinates per cell.",
    )
    control_cell_count: int = Field(
        gt=0,
        description="Projected canonical control cells.",
    )
    fit_cell_count: int = Field(
        gt=0,
        description="Projected cells belonging to fit perturbations.",
    )
    tune_cell_count: int = Field(
        gt=0,
        description="Projected cells belonging to tune perturbations.",
    )
    cell_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of projected cell identifiers in atlas order.",
    )
    gene_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered control-program gene axis.",
    )
    perturbation_labels_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of cell-aligned perturbation labels.",
    )
    split_labels_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of cell-aligned control, fit, and tune labels.",
    )
    fit_perturbations_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered fit perturbation axis.",
    )
    tune_perturbations_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered tune perturbation axis.",
    )
    hold_perturbations_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the unprojected hold perturbation axis.",
    )
    program_bank_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered gene-by-program matrix.",
    )
    coefficients_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the projected cell-by-program matrix.",
    )
    reconstruction_rmse_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of cellwise control-program reconstruction errors.",
    )
    solver: ControlStateSolverDiagnostics = Field(
        description="Numerical diagnostics from the NNLS projection."
    )

    @model_validator(mode="after")
    def validate_cell_partition(self) -> Self:
        """Require control, fit, and tune counts to cover every projected cell."""
        if (self.expression_surface == "control_adjusted_log1p_cp10k") != (
            self.adjustment_transform_sha256 is not None
        ):
            raise ValueError(
                "projection expression surface and control transform differ"
            )
        covered = self.control_cell_count + self.fit_cell_count + self.tune_cell_count
        if covered != self.cell_count:
            raise ValueError(
                "control, fit, and tune counts do not cover projected cells"
            )
        return self


@dataclass(frozen=True)
class ControlStateProjection:
    """Carry one validated control projection before persistence."""

    coefficients: np.ndarray
    reconstruction_rmse: np.ndarray
    cell_ids: np.ndarray
    gene_ids: np.ndarray
    perturbation_labels: np.ndarray
    split_labels: np.ndarray
    metadata: ControlStateMetadata


@dataclass(frozen=True)
class _ProgramBank:
    """Carry the validated arrays required from the persisted control bank."""

    programs: np.ndarray
    gene_ids: tuple[str, ...]
    metadata: ControlProgramBankMetadata


@dataclass(frozen=True)
class _SelectedCells:
    """Carry the atlas rows legally available to response reconstruction."""

    rows: np.ndarray
    cell_ids: np.ndarray
    perturbation_labels: np.ndarray
    split_labels: np.ndarray


def read_perturbation_split_order(path: Path | BinaryInput) -> PerturbationSplitOrder:
    """Read the pinned split declaration into one validated typed partition."""
    return PerturbationSplitOrder.model_validate_json(path.read_bytes())


def _load_program_bank(
    bank_path: FileSource,
    metadata_path: Path | BinaryInput,
) -> _ProgramBank:
    """Load and verify the program matrix and its ordered gene axis."""
    metadata = ControlProgramBankMetadata.model_validate_json(
        metadata_path.read_bytes()
    )
    with (
        open_binary(bank_path) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        required = {"programs", "gene_ids"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(
                f"control-program bank lacks required members: {sorted(missing)}"
            )
        programs = np.asarray(archive["programs"], dtype=np.float32, order="C")
        gene_ids = tuple(np.asarray(archive["gene_ids"]).astype(str).tolist())

    expected_shape = (metadata.control_gene_count, metadata.realized_rank)
    if programs.shape != expected_shape:
        raise ValueError("control-program matrix shape differs from its metadata")
    if len(gene_ids) != metadata.control_gene_count:
        raise ValueError("control-program gene axis differs from its metadata")
    if ordered_strings_sha256(gene_ids) != metadata.control_gene_ids_sha256:
        raise ValueError("control-program gene-axis digest changed")
    if typed_array_sha256(programs) != metadata.programs_sha256:
        raise ValueError("control-program matrix digest changed")
    if not np.isfinite(programs).all() or (programs < 0.0).any():
        raise ValueError("control programs must be finite and nonnegative")

    return _ProgramBank(
        programs=programs,
        gene_ids=gene_ids,
        metadata=metadata,
    )


def _select_cells(
    atlas: FastH5ADLoader,
    splits: PerturbationSplitOrder,
    *,
    control_label: str,
    control_cell_ids_sha256: str,
) -> _SelectedCells:
    """Select controls plus fit and tune cells while excluding every hold row."""
    if "gene" not in atlas.obs_keys:
        raise ValueError("slim atlas lacks the perturbation label field 'gene'")

    labels = atlas.read_obs_column("gene").astype(str)
    fit = set(splits.fit)
    tune = set(splits.tune)
    selected = (labels == control_label) | np.isin(
        labels,
        np.asarray(splits.projected_perturbations, dtype=str),
    )
    rows = np.flatnonzero(selected).astype(np.int64)
    if rows.size == 0:
        raise ValueError("control-state projection selected no atlas cells")

    selected_labels = labels[rows]
    split_labels = np.full(rows.size, "control", dtype="<U7")
    split_labels[np.isin(selected_labels, np.asarray(splits.fit, dtype=str))] = "fit"
    split_labels[np.isin(selected_labels, np.asarray(splits.tune, dtype=str))] = "tune"

    unresolved = set(selected_labels.tolist()).difference(
        {control_label},
        fit,
        tune,
    )
    if unresolved:
        raise ValueError(
            f"selected cells have unresolved split labels: {sorted(unresolved)[:8]}"
        )
    if set(selected_labels).intersection(splits.hold):
        raise ValueError("control-state projection selected hold-response rows")

    missing_fit = fit.difference(selected_labels.tolist())
    missing_tune = tune.difference(selected_labels.tolist())
    if missing_fit:
        raise ValueError(f"atlas lacks fit perturbations: {sorted(missing_fit)[:8]}")
    if missing_tune:
        raise ValueError(f"atlas lacks tune perturbations: {sorted(missing_tune)[:8]}")

    # A different QC rule can select a different set of controls from the
    # same raw atlas. The fitted bank records their IDs in atlas order.
    cell_ids = atlas.obs_names[rows].astype(str)
    controls = tuple(cell_ids[split_labels == "control"].tolist())
    if ordered_strings_sha256(controls) != control_cell_ids_sha256:
        raise ValueError("Control cells differ from those used to fit the program bank")
    return _SelectedCells(
        rows=rows,
        cell_ids=cell_ids,
        perturbation_labels=selected_labels,
        split_labels=split_labels,
    )


@dataclass(frozen=True)
class _ProjectionExecution:
    """Carry concatenated projections and their aggregate solver measurements."""

    coefficients: np.ndarray
    reconstruction_rmse: np.ndarray
    completed_iterations: int
    converged: bool
    maximum_update: float
    maximum_kkt_violation: float
    input_transfer_count: int
    input_transfer_bytes: int


def _read_canonical_atlas_metadata(path: FileSource) -> SlimAtlasMetadata:
    """Require the canonical log1p-CP10K expression contract."""
    metadata = read_slim_atlas_metadata(path)
    if metadata.expression_surface != CANONICAL_EXPRESSION_SURFACE:
        raise ValueError("control-state projection requires log1p_cp10k expression")
    if metadata.target_sum != CANONICAL_TARGET_SUM:
        raise ValueError("control-state projection requires a 10,000-count target")
    return metadata


def _prepare_projection_kernel(
    bank: _ProgramBank,
    device: str,
) -> DenseNNLSKernel:
    """Prepare the control-program NNLS kernel and reset GPU measurements."""

    execution_device = torch.device(device)
    if execution_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
        torch.cuda.reset_peak_memory_stats(execution_device)

    return prepare_dense_nnls(bank.programs, device=device)


def _validate_atlas_axes(
    atlas: FastH5ADLoader,
    metadata: SlimAtlasMetadata,
) -> None:
    """Require the loaded H5AD axes to match its canonical metadata."""
    if atlas.n_obs != metadata.selected_cell_count:
        raise ValueError("slim-atlas cell axis differs from its metadata")
    if atlas.n_vars != metadata.gene_count:
        raise ValueError("slim-atlas gene axis differs from its metadata")


def _project_selected_cells(
    atlas: FastH5ADLoader,
    selected: _SelectedCells,
    bank: _ProgramBank,
    kernel: DenseNNLSKernel,
    config: ControlStateProjectionConfig,
    adjustment: ControlAdjustmentBinding | None = None,
) -> _ProjectionExecution:
    """Read, upload, and project the complete selected expression surface once."""
    selected_expression = atlas.read_selected(
        row_idx=selected.rows,
        gene_ids=bank.gene_ids,
    )
    if selected_expression.missing_gene_ids:
        raise ValueError(
            "slim atlas lacks control-program genes: "
            f"{selected_expression.missing_gene_ids[:8]}"
        )
    if adjustment is None:
        expression = torch.as_tensor(
            selected_expression.values, dtype=torch.float32, device=kernel.basis.device
        )
    else:
        transform = adjustment.transform
        residuals = adjustment.residuals
        ieg, present, missing = _ieg_score(
            atlas, selected.rows, residuals.metadata.immediate_early_genes_present
        )
        if missing or present != residuals.metadata.immediate_early_genes_present:
            raise ValueError(
                "projection IEG covariate differs from the control transform"
            )
        mito = atlas.read_obs_column("mitopercent")[selected.rows].astype(np.float32)
        expression = apply_control_adjustment(
            selected_expression.values,
            mito,
            ieg,
            transform.means,
            transform.scales,
            residuals.regression_coefficients,
            residuals.gene_shifts,
            device=str(kernel.basis.device),
        )
    result = solve_dense_nnls_tensor(
        expression,
        kernel,
        max_iterations=config.max_iterations,
        tolerance=config.tolerance,
    )
    coefficients = (
        result.coefficients.detach().cpu().numpy().astype(np.float32, copy=False)
    )
    reconstruction_rmse = (
        result.reconstruction_rmse.detach().cpu().numpy().astype(np.float32, copy=False)
    )
    if not np.isfinite(coefficients).all() or (coefficients < 0.0).any():
        raise ValueError("control-state coefficients must be finite and nonnegative")
    if not np.isfinite(reconstruction_rmse).all():
        raise ValueError("control-state reconstruction errors must be finite")

    return _ProjectionExecution(
        coefficients=coefficients,
        reconstruction_rmse=reconstruction_rmse,
        completed_iterations=result.completed_iterations,
        converged=bool(result.converged.item()),
        maximum_update=float(result.maximum_update.item()),
        maximum_kkt_violation=float(result.maximum_kkt_violation.item()),
        input_transfer_count=1,
        input_transfer_bytes=selected_expression.values.nbytes,
    )


def _peak_device_memory(kernel: DenseNNLSKernel) -> int:
    """Return peak allocated CUDA bytes, or zero for a CPU kernel."""

    device = kernel.basis.device
    if device.type != "cuda":
        return 0
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device)


def _build_solver_diagnostics(
    execution: _ProjectionExecution,
    kernel: DenseNNLSKernel,
    config: ControlStateProjectionConfig,
    *,
    elapsed_seconds: float,
) -> ControlStateSolverDiagnostics:
    """Bind aggregate NNLS measurements to the configured execution."""
    device = kernel.basis.device

    return ControlStateSolverDiagnostics(
        method="accelerated_projected_gradient_nnls",
        precision="float64_iterations_float32_output",
        max_iterations=config.max_iterations,
        completed_iterations=execution.completed_iterations,
        tolerance=config.tolerance,
        step_size=float(kernel.step_size.item()),
        converged=execution.converged,
        maximum_coefficient_update=execution.maximum_update,
        maximum_kkt_violation=execution.maximum_kkt_violation,
        mean_reconstruction_rmse=float(execution.reconstruction_rmse.mean()),
        maximum_reconstruction_rmse=float(execution.reconstruction_rmse.max()),
        device=str(device),
        input_transfer_count=execution.input_transfer_count,
        input_transfer_bytes=execution.input_transfer_bytes,
        peak_device_memory_bytes=_peak_device_memory(kernel),
        elapsed_seconds=elapsed_seconds,
    )


def _build_projection_metadata(
    execution: _ProjectionExecution,
    selected: _SelectedCells,
    bank: _ProgramBank,
    splits: PerturbationSplitOrder,
    config: ControlStateProjectionConfig,
    solver: ControlStateSolverDiagnostics,
    adjustment: ControlAdjustmentBinding | None = None,
) -> ControlStateMetadata:
    """Bind the projected arrays to their ordered source axes."""
    return ControlStateMetadata(
        expression_surface="control_adjusted_log1p_cp10k"
        if adjustment is not None
        else "log1p_cp10k",
        adjustment_transform_sha256=adjustment.sha256
        if adjustment is not None
        else None,
        control_label=config.control_label,
        cell_count=int(execution.coefficients.shape[0]),
        gene_count=len(bank.gene_ids),
        component_count=int(execution.coefficients.shape[1]),
        control_cell_count=int(np.count_nonzero(selected.split_labels == "control")),
        fit_cell_count=int(np.count_nonzero(selected.split_labels == "fit")),
        tune_cell_count=int(np.count_nonzero(selected.split_labels == "tune")),
        cell_ids_sha256=ordered_strings_sha256(tuple(selected.cell_ids.tolist())),
        gene_ids_sha256=ordered_strings_sha256(bank.gene_ids),
        perturbation_labels_sha256=ordered_strings_sha256(
            tuple(selected.perturbation_labels.tolist())
        ),
        split_labels_sha256=ordered_strings_sha256(
            tuple(selected.split_labels.tolist())
        ),
        fit_perturbations_sha256=ordered_strings_sha256(splits.fit),
        tune_perturbations_sha256=ordered_strings_sha256(splits.tune),
        hold_perturbations_sha256=ordered_strings_sha256(splits.hold),
        program_bank_sha256=typed_array_sha256(bank.programs),
        coefficients_sha256=typed_array_sha256(execution.coefficients),
        reconstruction_rmse_sha256=typed_array_sha256(execution.reconstruction_rmse),
        solver=solver,
    )


def build_control_state_projection(
    slim_h5ad: FileSource,
    bank_path: FileSource,
    bank_metadata_path: Path | BinaryInput,
    split_path: Path | BinaryInput,
    config: ControlStateProjectionConfig,
    *,
    device: str = "cuda",
    adjustment: ControlAdjustmentBinding | None = None,
) -> ControlStateProjection:
    """Estimate nonnegative program weights for controls and FIT/TUNE cells.

    Read the atlas columns in the order stored with the program matrix.
    Each output row retains its cell ID, perturbation and split. HOLD cells
    have no role in matching treated cells to controls.
    """
    atlas_metadata = _read_canonical_atlas_metadata(slim_h5ad)
    bank = _load_program_bank(bank_path, bank_metadata_path)
    if adjustment is not None and (
        adjustment.transform.control_cell_ids_sha256
        != bank.metadata.control_cell_ids_sha256
        or adjustment.transform.control_gene_ids_sha256
        != bank.metadata.control_gene_ids_sha256
    ):
        raise ValueError("control adjustment was not fitted on the bank's control axes")
    splits = read_perturbation_split_order(split_path)
    kernel = _prepare_projection_kernel(bank, device)

    started_at = perf_counter()
    with open_binary(slim_h5ad) as stream, FastH5ADLoader(stream) as atlas:
        _validate_atlas_axes(atlas, atlas_metadata)
        selected = _select_cells(
            atlas,
            splits,
            control_label=config.control_label,
            control_cell_ids_sha256=bank.metadata.control_cell_ids_sha256,
        )
        execution = _project_selected_cells(
            atlas,
            selected,
            bank,
            kernel,
            config,
            adjustment,
        )

    solver = _build_solver_diagnostics(
        execution,
        kernel,
        config,
        elapsed_seconds=perf_counter() - started_at,
    )
    metadata = _build_projection_metadata(
        execution,
        selected,
        bank,
        splits,
        config,
        solver,
        adjustment,
    )
    return ControlStateProjection(
        coefficients=execution.coefficients,
        reconstruction_rmse=execution.reconstruction_rmse,
        cell_ids=selected.cell_ids,
        gene_ids=np.asarray(bank.gene_ids, dtype=str),
        perturbation_labels=selected.perturbation_labels,
        split_labels=selected.split_labels,
        metadata=metadata,
    )


def write_control_state_projection(
    destination: Path,
    metadata_destination: Path,
    projection: ControlStateProjection,
) -> None:
    """Persist control coordinates and their complete typed execution record."""
    write_deterministic_npz(
        destination,
        coefficients=projection.coefficients,
        reconstruction_rmse=projection.reconstruction_rmse,
        cell_ids=projection.cell_ids,
        gene_ids=projection.gene_ids,
        perturbation_labels=projection.perturbation_labels,
        split_labels=projection.split_labels,
    )
    metadata = projection.metadata
    if metadata.adjustment_transform_sha256 is None:
        # Preserve the original raw projection record's bytes and schema.
        payload = (
            metadata.model_dump_json(indent=2, exclude={"adjustment_transform_sha256"})
            + "\n"
        ).encode("utf-8")
    else:
        payload = model_json_bytes(metadata)
    write_bytes_atomic(metadata_destination, payload)
