"""Build fit-and-tune matched-control response residuals in ctrl19 space."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable, Literal, Self, cast

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rico.config import MatchedControlTransportConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.atlas import read_slim_atlas_metadata
from rico.domain.control_programs import write_deterministic_npz
from rico.domain.control_state import (
    ControlStateMetadata,
    PerturbationSplitOrder,
    read_perturbation_split_order,
)
from rico.domain.gene_panels import ResponseProgramPanel
from rico.files import atomic_output, write_bytes_atomic
from rico.hashing import ordered_strings_sha256, typed_array_sha256
from rico.serialization import model_json_bytes


class TransportRecord(BaseModel):
    """Make persisted transport records immutable and reject unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class TransportDiagnostics(TransportRecord):
    """Record the numerical state of one complete Sinkhorn execution."""

    method: Literal["unbalanced_sinkhorn_ctrl19"] = Field(
        default="unbalanced_sinkhorn_ctrl19",
        description="Transport algorithm and cost space used for matching.",
    )
    epsilon: float = Field(
        gt=0.0,
        description="Entropic regularization used by the transport kernel.",
    )
    marginal_relaxation: float = Field(
        gt=0.0,
        description="KL marginal-relaxation strength.",
    )
    iterations: int = Field(
        gt=0,
        description="Scaling iterations executed for every transport batch.",
    )
    convergence_tolerance: float = Field(
        gt=0.0,
        description="Scaling-update threshold used to report convergence.",
    )
    maximum_scaling_update: float = Field(
        ge=0.0,
        description="Largest final scaling-vector update across batches.",
    )
    converged: bool = Field(
        description="Whether every transport batch met the scaling tolerance."
    )
    whitening_ridge: float = Field(
        ge=0.0,
        description="Diagonal ridge used to whiten ctrl19 on control cells.",
    )
    control_cell_count: int = Field(
        gt=0,
        description="Canonical control cells available as transport donors.",
    )
    treated_cell_count: int = Field(
        gt=0,
        description="Fit and tune treated cells matched to controls.",
    )
    perturbation_count: int = Field(
        gt=0,
        description="Ordered fit and tune perturbations transported.",
    )
    group_count: int = Field(
        gt=0,
        description="Perturbation-local transport problems executed.",
    )
    total_transport_mass: float = Field(
        gt=0.0,
        description="Transport mass summed across all perturbations.",
    )
    maximum_row_marginal_error: float = Field(
        ge=0.0,
        description="Largest absolute treated-marginal discrepancy.",
    )
    maximum_column_marginal_error: float = Field(
        ge=0.0,
        description="Largest absolute control-marginal discrepancy.",
    )
    device: str = Field(
        min_length=1,
        description="Torch device used for transport.",
    )
    precision: Literal["float32"] = Field(
        default="float32",
        description="Floating-point precision used by transport.",
    )
    input_transfer_count: int = Field(
        ge=0,
        description="Host input tensors transferred to a CUDA device.",
    )
    input_transfer_bytes: int = Field(
        ge=0,
        description="Bytes in host input tensors transferred to a CUDA device.",
    )
    peak_device_memory_bytes: int = Field(
        ge=0,
        description="Peak CUDA allocation during transport.",
    )
    elapsed_seconds: float = Field(
        gt=0.0,
        description="Wall-clock seconds spent executing transport.",
    )


class MatchedControlResidualMetadata(TransportRecord):
    """Bind response residual arrays to their perturbation and gene axes."""

    schema_version: Literal[1] = Field(
        default=1,
        description="Persisted matched-control residual schema revision.",
    )
    expression_surface: Literal["log1p_cp10k"] = Field(
        default="log1p_cp10k",
        description="Canonical response-expression surface.",
    )
    perturbation_count: int = Field(
        gt=0,
        description="Ordered fit and tune perturbations in the output.",
    )
    response_gene_count: int = Field(
        gt=0,
        description="GEARS response genes represented by every output row.",
    )
    fit_perturbation_count: int = Field(
        gt=0,
        description="Fit perturbations represented in the output.",
    )
    tune_perturbation_count: int = Field(
        gt=0,
        description="Tune perturbations represented in the output.",
    )
    perturbation_labels_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered fit-then-tune perturbation axis.",
    )
    split_labels_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of output-aligned fit and tune labels.",
    )
    response_gene_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered GEARS response-gene axis.",
    )
    control_state_coefficients_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the cellwise ctrl19 coordinates used as transport cost.",
    )
    treated_means_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of perturbation-level treated expression means.",
    )
    matched_control_means_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of barycentric matched-control expression means.",
    )
    residuals_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of treated minus matched-control response vectors.",
    )
    residual_cell_count: int = Field(gt=0)
    residual_cell_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    residual_cell_perturbation_labels_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    residual_cell_split_labels_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cellwise_residuals_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    transport: TransportDiagnostics = Field(
        description="Aggregate numerical and execution diagnostics."
    )

    @model_validator(mode="after")
    def validate_partition(self) -> Self:
        """Require fit and tune counts to cover the perturbation axis."""
        if (
            self.fit_perturbation_count + self.tune_perturbation_count
            != self.perturbation_count
        ):
            raise ValueError("fit and tune counts do not cover perturbations")
        return self


@dataclass(frozen=True)
class MatchedControlResiduals:
    """Carry one complete fit-and-tune transport result before persistence."""

    perturbation_labels: np.ndarray
    split_labels: np.ndarray
    response_gene_ids: np.ndarray
    treated_means: np.ndarray
    matched_control_means: np.ndarray
    residuals: np.ndarray
    residual_cell_ids: np.ndarray
    residual_cell_perturbation_labels: np.ndarray
    residual_cell_split_labels: np.ndarray
    cellwise_residuals: np.ndarray
    transport_mass: np.ndarray
    transport_cost: np.ndarray
    row_marginal_error: np.ndarray
    column_marginal_error: np.ndarray
    metadata: MatchedControlResidualMetadata


@dataclass(frozen=True)
class _PerturbationGroup:
    """Identify one ordered perturbation's treated cells."""

    perturbation: str
    split: Literal["fit", "tune"]
    state_rows: np.ndarray
    atlas_rows: np.ndarray


@dataclass(frozen=True)
class _SinkhornResult:
    """Carry one perturbation transport plan and its final scaling update."""

    plan: torch.Tensor
    maximum_scaling_update: torch.Tensor


@dataclass(frozen=True)
class _TransportExecution:
    """Carry output arrays and aggregate measurements from all groups."""

    treated_means: np.ndarray
    matched_control_means: np.ndarray
    transport_mass: np.ndarray
    transport_cost: np.ndarray
    cellwise_residuals: np.ndarray
    row_marginal_error: np.ndarray
    column_marginal_error: np.ndarray
    maximum_scaling_update: float
    group_count: int
    input_transfer_count: int
    input_transfer_bytes: int


@dataclass(frozen=True)
class _ControlState:
    """Carry validated cellwise ctrl19 coordinates and aligned identities."""

    coefficients: np.ndarray
    reconstruction_rmse: np.ndarray
    cell_ids: np.ndarray
    gene_ids: np.ndarray
    perturbation_labels: np.ndarray
    split_labels: np.ndarray
    metadata: ControlStateMetadata


def _read_control_state_archive(
    state_path: Path,
    metadata: ControlStateMetadata,
) -> _ControlState:
    """Deserialize the complete control-state archive without validating it."""
    required = {
        "coefficients",
        "reconstruction_rmse",
        "cell_ids",
        "gene_ids",
        "perturbation_labels",
        "split_labels",
    }
    with np.load(state_path, allow_pickle=False) as archive:
        if set(archive.files) != required:
            raise ValueError("control-state archive has an unexpected schema")
        return _ControlState(
            coefficients=np.asarray(
                archive["coefficients"],
                dtype=np.float32,
                order="C",
            ),
            reconstruction_rmse=np.asarray(
                archive["reconstruction_rmse"],
                dtype=np.float32,
            ),
            cell_ids=np.asarray(archive["cell_ids"]).astype(str),
            gene_ids=np.asarray(archive["gene_ids"]).astype(str),
            perturbation_labels=np.asarray(archive["perturbation_labels"]).astype(str),
            split_labels=np.asarray(archive["split_labels"]).astype(str),
            metadata=metadata,
        )


def _validate_control_state_shapes(state: _ControlState) -> None:
    """Require every archive member to match its declared axis."""
    metadata = state.metadata
    expected_rows = metadata.cell_count
    if state.coefficients.shape != (
        expected_rows,
        metadata.component_count,
    ):
        raise ValueError("control-state coefficient shape differs from metadata")
    if state.reconstruction_rmse.shape != (expected_rows,):
        raise ValueError("control-state reconstruction errors differ from metadata")
    if state.cell_ids.shape != (expected_rows,):
        raise ValueError("control-state cell axis differs from metadata")
    if state.gene_ids.shape != (metadata.gene_count,):
        raise ValueError("control-state gene axis differs from metadata")
    if state.perturbation_labels.shape != (expected_rows,):
        raise ValueError("control-state perturbation axis differs from metadata")
    if state.split_labels.shape != (expected_rows,):
        raise ValueError("control-state split axis differs from metadata")


def _validate_control_state_digests(state: _ControlState) -> None:
    """Recompute every digest consumed from the control-state archive."""
    metadata = state.metadata
    if typed_array_sha256(state.coefficients) != metadata.coefficients_sha256:
        raise ValueError("control-state coefficient digest changed")
    if (
        typed_array_sha256(state.reconstruction_rmse)
        != metadata.reconstruction_rmse_sha256
    ):
        raise ValueError("control-state reconstruction-error digest changed")
    if (
        ordered_strings_sha256(tuple(state.cell_ids.tolist()))
        != metadata.cell_ids_sha256
    ):
        raise ValueError("control-state cell-axis digest changed")
    if (
        ordered_strings_sha256(tuple(state.gene_ids.tolist()))
        != metadata.gene_ids_sha256
    ):
        raise ValueError("control-state gene-axis digest changed")
    if (
        ordered_strings_sha256(tuple(state.perturbation_labels.tolist()))
        != metadata.perturbation_labels_sha256
    ):
        raise ValueError("control-state perturbation-axis digest changed")
    if (
        ordered_strings_sha256(tuple(state.split_labels.tolist()))
        != metadata.split_labels_sha256
    ):
        raise ValueError("control-state split-axis digest changed")


def _validate_control_state_values(state: _ControlState) -> None:
    """Require finite nonnegative coordinates and legal split labels."""
    illegal_splits = set(state.split_labels.tolist()).difference(
        {"control", "fit", "tune"}
    )
    if illegal_splits:
        raise ValueError(
            f"control-state archive contains illegal splits: {sorted(illegal_splits)}"
        )
    if not np.isfinite(state.coefficients).all():
        raise ValueError("control-state coefficients must be finite")
    if (state.coefficients < 0.0).any():
        raise ValueError("control-state coefficients must be nonnegative")
    if not np.isfinite(state.reconstruction_rmse).all():
        raise ValueError("control-state reconstruction errors must be finite")
    if (state.reconstruction_rmse < 0.0).any():
        raise ValueError("control-state reconstruction errors must be nonnegative")


def _load_control_state(
    state_path: Path,
    metadata_path: Path,
) -> _ControlState:
    """Load and validate one complete cellwise ctrl19 artifact."""
    metadata = ControlStateMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )
    state = _read_control_state_archive(state_path, metadata)
    _validate_control_state_shapes(state)
    _validate_control_state_digests(state)
    _validate_control_state_values(state)
    return state


def _validate_split_identity(
    state: _ControlState,
    splits: PerturbationSplitOrder,
) -> None:
    """Require the split artifact to match the control-state provenance."""
    if ordered_strings_sha256(splits.fit) != state.metadata.fit_perturbations_sha256:
        raise ValueError("fit perturbation order differs from control state")
    if ordered_strings_sha256(splits.tune) != state.metadata.tune_perturbations_sha256:
        raise ValueError("tune perturbation order differs from control state")
    if ordered_strings_sha256(splits.hold) != state.metadata.hold_perturbations_sha256:
        raise ValueError("hold perturbation order differs from control state")


def _response_gene_ids(panel: ResponseProgramPanel) -> tuple[str, ...]:
    """Return GEARS genes in their declared benchmark order."""
    return tuple(gene.ensembl_gene_id for gene in panel.genes)


def _atlas_rows_for_cells(
    atlas: FastH5ADLoader,
    cell_ids: np.ndarray,
) -> np.ndarray:
    """Resolve persisted cell identifiers back to canonical atlas rows."""
    row_by_cell = {
        str(cell_id): row for row, cell_id in enumerate(atlas.obs_names.tolist())
    }
    missing = [str(cell_id) for cell_id in cell_ids if str(cell_id) not in row_by_cell]
    if missing:
        raise ValueError(f"slim atlas lacks projected cells: {missing[:8]}")
    return np.asarray(
        [row_by_cell[str(cell_id)] for cell_id in cell_ids],
        dtype=np.int64,
    )


def _build_groups(
    state: _ControlState,
    splits: PerturbationSplitOrder,
    atlas_rows: np.ndarray,
) -> tuple[_PerturbationGroup, ...]:
    """Build one treated-cell group per fit and tune perturbation."""
    groups: list[_PerturbationGroup] = []
    rows_by_key: dict[tuple[str, str], list[int]] = {}
    for row, (split, perturbation) in enumerate(
        zip(state.split_labels, state.perturbation_labels, strict=True)
    ):
        rows_by_key.setdefault((str(split), str(perturbation)), []).append(row)
    pairs: tuple[
        tuple[Literal["fit", "tune"], object],
        tuple[Literal["fit", "tune"], object],
    ] = (
        ("fit", splits.fit),
        ("tune", splits.tune),
    )
    for split_name, perturbations in pairs:
        for perturbation in cast(Iterable, perturbations):
            rows = np.asarray(
                rows_by_key.get((split_name, perturbation), ()), dtype=np.int64
            )
            if rows.size == 0:
                raise ValueError(
                    f"control state lacks {split_name} perturbation {perturbation}"
                )
            groups.append(
                _PerturbationGroup(
                    perturbation=perturbation,
                    split=split_name,
                    state_rows=rows,
                    atlas_rows=atlas_rows[rows],
                )
            )
    return tuple(groups)


def _whiten_on_controls(
    coefficients: np.ndarray,
    control_mask: np.ndarray,
    *,
    ridge: float,
) -> np.ndarray:
    """Center and whiten ctrl19 using only canonical control cells."""
    controls = coefficients[control_mask]
    if controls.shape[0] == 0:
        raise ValueError("transport requires canonical control cells")
    mean = controls.mean(axis=0, keepdims=True)
    centered = np.asarray(coefficients - mean, dtype=np.float32)
    control_centered = centered[control_mask]
    covariance = (control_centered.T @ control_centered) / float(
        control_centered.shape[0]
    )
    covariance += np.eye(covariance.shape[0], dtype=np.float32) * ridge
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 1.0e-8)
    whitening = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    return np.asarray(centered @ whitening, dtype=np.float32, order="C")


def _pairwise_squared_distances(
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Compute nonnegative squared distances between two cell matrices."""
    left_norm = (left * left).sum(dim=1, keepdim=True)
    right_norm = (right * right).sum(dim=1).unsqueeze(0)
    products = left @ right.T
    return torch.clamp(left_norm + right_norm - 2.0 * products, min=0.0)


def _sinkhorn_plan(
    cost: torch.Tensor,
    treated_mass: torch.Tensor,
    control_mass: torch.Tensor,
    config: MatchedControlTransportConfig,
) -> _SinkhornResult:
    """Solve one perturbation-local unbalanced transport plan."""
    relaxation = config.marginal_relaxation / (
        config.marginal_relaxation + config.epsilon
    )
    kernel = torch.exp(-cost * config.cost_scale / config.epsilon).clamp_min(1.0e-30)
    treated_scaling = torch.ones_like(treated_mass) / float(treated_mass.numel())
    control_scaling = torch.ones_like(control_mass) / float(control_mass.numel())
    maximum_update = torch.full((), torch.inf, device=cost.device, dtype=cost.dtype)

    for _ in range(config.iterations):
        previous_treated = treated_scaling
        previous_control = control_scaling
        kernel_control = (
            (kernel @ control_scaling.unsqueeze(-1)).squeeze(-1).clamp_min(1.0e-30)
        )
        treated_scaling = torch.pow(
            treated_mass / kernel_control,
            relaxation,
        )
        kernel_treated = (
            (kernel.T @ treated_scaling.unsqueeze(-1)).squeeze(-1).clamp_min(1.0e-30)
        )
        control_scaling = torch.pow(
            control_mass / kernel_treated,
            relaxation,
        )
        maximum_update = torch.maximum(
            (treated_scaling - previous_treated).abs().amax(),
            (control_scaling - previous_control).abs().amax(),
        )

    plan = treated_scaling.unsqueeze(1) * kernel * control_scaling.unsqueeze(0)
    return _SinkhornResult(
        plan=plan,
        maximum_scaling_update=maximum_update,
    )


def _run_transport(
    atlas: FastH5ADLoader,
    state: _ControlState,
    groups: tuple[_PerturbationGroup, ...],
    response_gene_ids: tuple[str, ...],
    control_atlas_rows: np.ndarray,
    whitened_state: np.ndarray,
    config: MatchedControlTransportConfig,
    *,
    device: str,
) -> _TransportExecution:
    """Keep full inputs resident and solve one perturbation-local plan at a time."""
    execution_device = torch.device(device)
    if execution_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if execution_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(execution_device)

    expression = atlas.read_selected(
        row_idx=np.concatenate(
            (control_atlas_rows, *(group.atlas_rows for group in groups))
        ),
        gene_ids=response_gene_ids,
    )
    if expression.missing_gene_ids:
        raise ValueError(
            f"slim atlas lacks response genes: {expression.missing_gene_ids[:8]}"
        )
    expression_tensor = torch.as_tensor(
        np.asarray(expression.values, dtype=np.float32, order="C"),
        device=execution_device,
    )
    state_tensor = torch.as_tensor(
        whitened_state,
        device=execution_device,
    )
    control_count = control_atlas_rows.size
    control_state_rows = torch.as_tensor(
        np.flatnonzero(state.split_labels == "control"),
        dtype=torch.long,
        device=execution_device,
    )
    control_state = state_tensor.index_select(0, control_state_rows)
    control_expression_tensor = expression_tensor[:control_count]

    treated_means: list[torch.Tensor] = []
    matched_means: list[torch.Tensor] = []
    cellwise_residuals: list[torch.Tensor] = []
    transport_mass: list[torch.Tensor] = []
    transport_cost: list[torch.Tensor] = []
    row_error: list[torch.Tensor] = []
    column_error: list[torch.Tensor] = []
    maximum_scaling_update = torch.zeros(
        (), device=execution_device, dtype=torch.float32
    )
    expression_offset = control_count
    for group in groups:
        size = group.state_rows.size
        treated_rows = torch.as_tensor(
            group.state_rows, dtype=torch.long, device=execution_device
        )
        treated_state = state_tensor.index_select(0, treated_rows)
        treated_expression = expression_tensor[
            expression_offset : expression_offset + size
        ]
        expression_offset += size
        treated_mass = torch.full(
            (size,),
            1.0 / float(size),
            device=execution_device,
            dtype=torch.float32,
        )
        control_mass = torch.full(
            (control_expression_tensor.shape[0],),
            1.0 / float(control_expression_tensor.shape[0]),
            device=execution_device,
            dtype=torch.float32,
        )
        cost = _pairwise_squared_distances(
            treated_state,
            control_state,
        ) / float(state.coefficients.shape[1])
        sinkhorn = _sinkhorn_plan(
            cost,
            treated_mass,
            control_mass,
            config,
        )
        plan = sinkhorn.plan
        row_mass = plan.sum(dim=1).clamp_min(1.0e-30)
        normalized_plan = plan / row_mass.unsqueeze(1)
        matched_cells = normalized_plan @ control_expression_tensor
        plan_mass = plan.sum()
        treated_means.append(treated_expression.mean(dim=0))
        matched_means.append(matched_cells.mean(dim=0))
        cellwise_residuals.append(treated_expression - matched_cells)
        transport_mass.append(plan_mass)
        transport_cost.append((plan * cost).sum() / plan_mass.clamp_min(1.0e-30))
        row_error.append((plan.sum(dim=1) - treated_mass).abs().amax())
        column_error.append((plan.sum(dim=0) - control_mass).abs().amax())
        maximum_scaling_update = torch.maximum(
            maximum_scaling_update,
            sinkhorn.maximum_scaling_update,
        )

    def numpy(values: list[torch.Tensor]) -> np.ndarray:
        return torch.stack(values).detach().cpu().numpy().astype(np.float32, copy=False)

    return _TransportExecution(
        treated_means=numpy(treated_means),
        matched_control_means=numpy(matched_means),
        transport_mass=numpy(transport_mass),
        transport_cost=numpy(transport_cost),
        row_marginal_error=numpy(row_error),
        cellwise_residuals=(
            torch.cat(cellwise_residuals)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        ),
        column_marginal_error=numpy(column_error),
        maximum_scaling_update=float(maximum_scaling_update.item()),
        group_count=len(groups),
        input_transfer_count=2 if execution_device.type == "cuda" else 0,
        input_transfer_bytes=(
            expression.values.nbytes + whitened_state.nbytes
            if execution_device.type == "cuda"
            else 0
        ),
    )


def build_matched_control_residuals(
    slim_h5ad: Path,
    control_state_path: Path,
    control_state_metadata_path: Path,
    response_panel_path: Path,
    split_path: Path,
    config: MatchedControlTransportConfig,
    *,
    device: str = "cuda",
) -> MatchedControlResiduals:
    """Build ordered fit-and-tune response means from ctrl19 transport."""
    state = _load_control_state(
        control_state_path,
        control_state_metadata_path,
    )
    splits = read_perturbation_split_order(split_path)
    _validate_split_identity(state, splits)

    panel = ResponseProgramPanel.model_validate_json(
        response_panel_path.read_text(encoding="utf-8")
    )
    response_gene_ids = _response_gene_ids(panel)
    control_mask = state.split_labels == "control"
    whitened_state = _whiten_on_controls(
        state.coefficients,
        control_mask,
        ridge=config.whitening_ridge,
    )

    atlas_metadata = read_slim_atlas_metadata(slim_h5ad)
    if atlas_metadata.expression_surface != "log1p_cp10k":
        raise ValueError("transport requires log1p_cp10k expression")

    started_at = perf_counter()
    with FastH5ADLoader(slim_h5ad) as atlas:
        state_atlas_rows = _atlas_rows_for_cells(atlas, state.cell_ids)
        groups = _build_groups(state, splits, state_atlas_rows)
        execution = _run_transport(
            atlas,
            state,
            groups,
            response_gene_ids,
            state_atlas_rows[control_mask],
            whitened_state,
            config,
            device=device,
        )

    execution_device = torch.device(device)
    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
        peak_memory = torch.cuda.max_memory_allocated(execution_device)
    else:
        peak_memory = 0

    perturbation_labels = np.asarray(
        [group.perturbation for group in groups],
        dtype=str,
    )
    split_labels = np.asarray(
        [group.split for group in groups],
        dtype=str,
    )
    residuals = np.asarray(
        execution.treated_means - execution.matched_control_means,
        dtype=np.float32,
    )
    diagnostics = TransportDiagnostics(
        epsilon=config.epsilon,
        marginal_relaxation=config.marginal_relaxation,
        iterations=config.iterations,
        convergence_tolerance=config.convergence_tolerance,
        maximum_scaling_update=execution.maximum_scaling_update,
        converged=(execution.maximum_scaling_update <= config.convergence_tolerance),
        whitening_ridge=config.whitening_ridge,
        control_cell_count=int(np.count_nonzero(control_mask)),
        treated_cell_count=int(sum(group.state_rows.size for group in groups)),
        perturbation_count=len(groups),
        group_count=execution.group_count,
        total_transport_mass=float(execution.transport_mass.sum()),
        maximum_row_marginal_error=float(execution.row_marginal_error.max()),
        maximum_column_marginal_error=float(execution.column_marginal_error.max()),
        device=str(execution_device),
        input_transfer_count=execution.input_transfer_count,
        input_transfer_bytes=execution.input_transfer_bytes,
        peak_device_memory_bytes=peak_memory,
        elapsed_seconds=perf_counter() - started_at,
    )
    residual_state_rows = np.concatenate([group.state_rows for group in groups]).astype(
        np.int64
    )
    residual_cell_ids = state.cell_ids[residual_state_rows]
    residual_cell_perturbation_labels = state.perturbation_labels[residual_state_rows]
    residual_cell_split_labels = state.split_labels[residual_state_rows]
    metadata = MatchedControlResidualMetadata(
        perturbation_count=len(groups),
        response_gene_count=len(response_gene_ids),
        fit_perturbation_count=len(splits.fit),
        tune_perturbation_count=len(splits.tune),
        perturbation_labels_sha256=ordered_strings_sha256(
            tuple(perturbation_labels.tolist())
        ),
        split_labels_sha256=ordered_strings_sha256(tuple(split_labels.tolist())),
        response_gene_ids_sha256=ordered_strings_sha256(response_gene_ids),
        control_state_coefficients_sha256=(state.metadata.coefficients_sha256),
        treated_means_sha256=typed_array_sha256(execution.treated_means),
        matched_control_means_sha256=typed_array_sha256(
            execution.matched_control_means
        ),
        residuals_sha256=typed_array_sha256(residuals),
        residual_cell_count=int(residual_cell_ids.shape[0]),
        residual_cell_ids_sha256=ordered_strings_sha256(
            tuple(residual_cell_ids.tolist())
        ),
        residual_cell_perturbation_labels_sha256=ordered_strings_sha256(
            tuple(residual_cell_perturbation_labels.tolist())
        ),
        residual_cell_split_labels_sha256=ordered_strings_sha256(
            tuple(residual_cell_split_labels.tolist())
        ),
        cellwise_residuals_sha256=typed_array_sha256(execution.cellwise_residuals),
        transport=diagnostics,
    )

    return MatchedControlResiduals(
        perturbation_labels=perturbation_labels,
        split_labels=split_labels,
        response_gene_ids=np.asarray(response_gene_ids, dtype=str),
        treated_means=execution.treated_means,
        matched_control_means=execution.matched_control_means,
        residuals=residuals,
        residual_cell_ids=residual_cell_ids,
        residual_cell_perturbation_labels=residual_cell_perturbation_labels.tolist(),
        residual_cell_split_labels=residual_cell_split_labels.tolist(),
        cellwise_residuals=execution.cellwise_residuals,
        transport_mass=execution.transport_mass,
        transport_cost=execution.transport_cost,
        row_marginal_error=execution.row_marginal_error,
        column_marginal_error=execution.column_marginal_error,
        metadata=metadata,
    )


def write_matched_control_residuals(
    destination: Path,
    cellwise_destination: Path,
    metadata_destination: Path,
    result: MatchedControlResiduals,
) -> None:
    """Write summary residuals, cellwise residuals, and metadata atomically."""

    write_deterministic_npz(
        destination,
        perturbation_labels=result.perturbation_labels,
        split_labels=result.split_labels,
        response_gene_ids=result.response_gene_ids,
        treated_means=result.treated_means,
        matched_control_means=result.matched_control_means,
        residuals=result.residuals,
        transport_mass=result.transport_mass,
        transport_cost=result.transport_cost,
        row_marginal_error=result.row_marginal_error,
        column_marginal_error=result.column_marginal_error,
        residual_cell_ids=result.residual_cell_ids,
        residual_cell_perturbation_labels=(result.residual_cell_perturbation_labels),
        residual_cell_split_labels=result.residual_cell_split_labels,
    )
    with atomic_output(cellwise_destination) as temporary:
        with temporary.open("wb") as handle:
            np.save(
                handle,
                result.cellwise_residuals,
                allow_pickle=False,
            )
    write_bytes_atomic(
        metadata_destination,
        model_json_bytes(result.metadata),
    )
