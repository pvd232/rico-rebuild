"""Validate saved transport records and solve control-state optimal transport."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rico.config import MatchedControlTransportConfig
from rico.domain.control_state import (
    ControlStateMetadata,
)
from rico.files import BinaryInput, FileSource, open_binary
from rico.hashing import ordered_strings_sha256, typed_array_sha256


class TransportRecord(BaseModel):
    """Make persisted transport records immutable and reject unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class TransportDiagnostics(TransportRecord):
    """Record the numerical state of one complete Sinkhorn execution."""

    method: Literal["unbalanced_sinkhorn_control"] = Field(
        default="unbalanced_sinkhorn_control",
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
        description="Diagonal ridge used to whiten control on control cells.",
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
        description="Digest of the cellwise control coordinates used as transport cost.",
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
class _SinkhornResult:
    """Carry one perturbation transport plan and its final scaling update."""

    plan: torch.Tensor
    maximum_scaling_update: torch.Tensor


@dataclass(frozen=True)
class _ControlState:
    """Carry validated cellwise control coordinates and aligned identities."""

    coefficients: np.ndarray
    reconstruction_rmse: np.ndarray
    cell_ids: np.ndarray
    gene_ids: np.ndarray
    perturbation_labels: np.ndarray
    split_labels: np.ndarray
    metadata: ControlStateMetadata


def _read_control_state_archive(
    state_path: FileSource,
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
    with (
        open_binary(state_path) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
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
    state_path: FileSource,
    metadata_path: Path | BinaryInput,
) -> _ControlState:
    """Load and validate one complete cellwise control artifact."""
    metadata = ControlStateMetadata.model_validate_json(metadata_path.read_bytes())
    state = _read_control_state_archive(state_path, metadata)
    _validate_control_state_shapes(state)
    _validate_control_state_digests(state)
    _validate_control_state_values(state)
    return state


def _whiten_on_controls(
    coefficients: np.ndarray,
    control_mask: np.ndarray,
    *,
    ridge: float,
) -> np.ndarray:
    """Center and whiten control using only canonical control cells."""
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
