"""Fit a direct low-rank response basis from matched-control residuals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from rico.config import ResponseCoordinateConfig
from rico.domain.control_programs import write_deterministic_npz
from rico.domain.transport_residuals import MatchedControlResidualMetadata
from rico.files import write_bytes_atomic
from rico.hashing import ordered_strings_sha256, typed_array_sha256
from rico.serialization import model_json_bytes


class ResponseCoordinateDiagnostics(BaseModel):
    """Record numerical diagnostics for the direct FIT-only SVD."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["fit_only_truncated_svd"] = "fit_only_truncated_svd"
    component_count: int = Field(gt=0)
    fit_rows: int = Field(gt=0)
    tune_rows: int = Field(gt=0)
    response_gene_count: int = Field(gt=0)
    mean_fit_reconstruction_rmse: float = Field(ge=0.0)
    maximum_fit_reconstruction_rmse: float = Field(ge=0.0)
    mean_tune_reconstruction_rmse: float = Field(ge=0.0)
    maximum_tune_reconstruction_rmse: float = Field(ge=0.0)
    device: str = Field(min_length=1)
    precision: Literal["float32"] = "float32"
    peak_device_memory_bytes: int = Field(ge=0)
    elapsed_seconds: float = Field(gt=0.0)


class ResponseCoordinateMetadata(BaseModel):
    """Bind direct response coordinates to their matched-residual source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2] = 2
    fitted_splits: tuple[Literal["fit"], ...] = ("fit",)
    projected_splits: tuple[Literal["fit", "tune"], ...] = ("fit", "tune")
    fit_count: int = Field(gt=0)
    tune_count: int = Field(gt=0)
    response_gene_count: int = Field(gt=0)
    component_count: int = Field(gt=0)
    fit_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tune_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    response_gene_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_residuals_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decoder_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    coefficient_fit_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    coefficient_tune_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    singular_values_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    fit_reconstruction_rmse_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tune_reconstruction_rmse_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    diagnostics: ResponseCoordinateDiagnostics


@dataclass(frozen=True)
class ResponseCoordinates:
    """Carry the frozen direct response basis and projected split coordinates."""

    decoder: np.ndarray
    coefficient_fit: np.ndarray
    coefficient_tune: np.ndarray
    singular_values: np.ndarray
    fit_reconstruction_rmse: np.ndarray
    tune_reconstruction_rmse: np.ndarray
    perts_fit: np.ndarray
    perts_tune: np.ndarray
    response_gene_ids: np.ndarray
    metadata: ResponseCoordinateMetadata


@dataclass(frozen=True)
class _MatchedResiduals:
    residual_fit: np.ndarray
    residual_tune: np.ndarray
    perts_fit: np.ndarray
    perts_tune: np.ndarray
    response_gene_ids: np.ndarray
    metadata: MatchedControlResidualMetadata


def _load_matched_residuals(
    path: Path,
    metadata_path: Path,
) -> _MatchedResiduals:
    """Load and authenticate ordered fit/tune perturbation residual means."""
    metadata = MatchedControlResidualMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )
    with np.load(path, allow_pickle=False) as archive:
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
        if set(archive.files) != required:
            raise ValueError("matched-control residual archive has an unexpected schema")

        perturbations = np.asarray(archive["perturbation_labels"]).astype(str)
        split_labels = np.asarray(archive["split_labels"]).astype(str)
        genes = np.asarray(archive["response_gene_ids"]).astype(str)
        residuals = np.asarray(archive["residuals"], dtype=np.float32, order="C")

    if residuals.shape != (
        metadata.perturbation_count,
        metadata.response_gene_count,
    ):
        raise ValueError("matched-control residual dimensions differ from metadata")
    if typed_array_sha256(residuals) != metadata.residuals_sha256:
        raise ValueError("matched-control residual bytes changed")
    if (
        ordered_strings_sha256(tuple(perturbations.tolist()))
        != metadata.perturbation_labels_sha256
    ):
        raise ValueError("matched-control perturbation order changed")
    if (
        ordered_strings_sha256(tuple(split_labels.tolist()))
        != metadata.split_labels_sha256
    ):
        raise ValueError("matched-control split order changed")
    if (
        ordered_strings_sha256(tuple(genes.tolist()))
        != metadata.response_gene_ids_sha256
    ):
        raise ValueError("matched-control response-gene order changed")
    if set(split_labels.tolist()) != {"fit", "tune"}:
        raise ValueError("direct response SVD accepts only fit and tune residual rows")

    fit_mask = split_labels == "fit"
    tune_mask = split_labels == "tune"
    if int(fit_mask.sum()) != metadata.fit_perturbation_count:
        raise ValueError("fit residual count differs from metadata")
    if int(tune_mask.sum()) != metadata.tune_perturbation_count:
        raise ValueError("tune residual count differs from metadata")

    return _MatchedResiduals(
        residual_fit=np.asarray(residuals[fit_mask], dtype=np.float32, order="C"),
        residual_tune=np.asarray(residuals[tune_mask], dtype=np.float32, order="C"),
        perts_fit=perturbations[fit_mask],
        perts_tune=perturbations[tune_mask],
        response_gene_ids=genes,
        metadata=metadata,
    )


def build_response_coordinates(
    residual_archive_path: Path,
    residual_metadata_path: Path,
    config: ResponseCoordinateConfig,
    *,
    device: str = "cuda",
) -> ResponseCoordinates:
    """Fit rank-k SVD on FIT residual means and project TUNE into the frozen basis."""
    inputs = _load_matched_residuals(
        residual_archive_path,
        residual_metadata_path,
    )
    rank_limit = min(inputs.residual_fit.shape)
    if config.component_count >= rank_limit:
        raise ValueError(
            f"response SVD rank {config.component_count} must be below FIT rank limit "
            f"{rank_limit}"
        )

    execution_device = torch.device(device)
    if execution_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.synchronize(execution_device)
        torch.cuda.reset_peak_memory_stats(execution_device)

    started = perf_counter()
    fit = torch.as_tensor(
        inputs.residual_fit,
        device=execution_device,
        dtype=torch.float32,
    )
    tune = torch.as_tensor(
        inputs.residual_tune,
        device=execution_device,
        dtype=torch.float32,
    )

    _, singular_values, right_vectors = torch.linalg.svd(
        fit,
        full_matrices=False,
    )
    kept = int(config.component_count)
    decoder = right_vectors[:kept].T.contiguous()
    coefficient_fit = fit @ decoder
    coefficient_tune = tune @ decoder

    fit_reconstruction = coefficient_fit @ decoder.T
    tune_reconstruction = coefficient_tune @ decoder.T
    fit_rmse = torch.sqrt((fit - fit_reconstruction).square().mean(dim=1))
    tune_rmse = torch.sqrt((tune - tune_reconstruction).square().mean(dim=1))

    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
        peak_memory = int(torch.cuda.max_memory_allocated(execution_device))
    else:
        peak_memory = 0

    decoder_np = decoder.detach().cpu().numpy().astype(np.float32, copy=False)
    fit_np = coefficient_fit.detach().cpu().numpy().astype(np.float32, copy=False)
    tune_np = coefficient_tune.detach().cpu().numpy().astype(np.float32, copy=False)
    singular_np = (
        singular_values[:kept].detach().cpu().numpy().astype(np.float32, copy=False)
    )
    fit_rmse_np = fit_rmse.detach().cpu().numpy().astype(np.float32, copy=False)
    tune_rmse_np = tune_rmse.detach().cpu().numpy().astype(np.float32, copy=False)

    diagnostics = ResponseCoordinateDiagnostics(
        component_count=kept,
        fit_rows=int(fit_np.shape[0]),
        tune_rows=int(tune_np.shape[0]),
        response_gene_count=int(decoder_np.shape[0]),
        mean_fit_reconstruction_rmse=float(fit_rmse_np.mean()),
        maximum_fit_reconstruction_rmse=float(fit_rmse_np.max()),
        mean_tune_reconstruction_rmse=float(tune_rmse_np.mean()),
        maximum_tune_reconstruction_rmse=float(tune_rmse_np.max()),
        device=str(execution_device),
        peak_device_memory_bytes=peak_memory,
        elapsed_seconds=perf_counter() - started,
    )
    metadata = ResponseCoordinateMetadata(
        fit_count=int(fit_np.shape[0]),
        tune_count=int(tune_np.shape[0]),
        response_gene_count=int(decoder_np.shape[0]),
        component_count=kept,
        fit_perturbations_sha256=ordered_strings_sha256(
            tuple(inputs.perts_fit.tolist())
        ),
        tune_perturbations_sha256=ordered_strings_sha256(
            tuple(inputs.perts_tune.tolist())
        ),
        response_gene_ids_sha256=ordered_strings_sha256(
            tuple(inputs.response_gene_ids.tolist())
        ),
        source_residuals_sha256=inputs.metadata.residuals_sha256,
        decoder_sha256=typed_array_sha256(decoder_np),
        coefficient_fit_sha256=typed_array_sha256(fit_np),
        coefficient_tune_sha256=typed_array_sha256(tune_np),
        singular_values_sha256=typed_array_sha256(singular_np),
        fit_reconstruction_rmse_sha256=typed_array_sha256(fit_rmse_np),
        tune_reconstruction_rmse_sha256=typed_array_sha256(tune_rmse_np),
        diagnostics=diagnostics,
    )
    return ResponseCoordinates(
        decoder=decoder_np,
        coefficient_fit=fit_np,
        coefficient_tune=tune_np,
        singular_values=singular_np,
        fit_reconstruction_rmse=fit_rmse_np,
        tune_reconstruction_rmse=tune_rmse_np,
        perts_fit=inputs.perts_fit,
        perts_tune=inputs.perts_tune,
        response_gene_ids=inputs.response_gene_ids,
        metadata=metadata,
    )


def write_response_coordinates(
    destination: Path,
    metadata_destination: Path,
    coordinates: ResponseCoordinates,
) -> None:
    """Persist the direct response basis and split coordinates deterministically."""
    write_deterministic_npz(
        destination,
        response_decoder=coordinates.decoder,
        coefficient_targets_fit=coordinates.coefficient_fit,
        coefficient_targets_tune=coordinates.coefficient_tune,
        singular_values=coordinates.singular_values,
        reconstruction_rmse_fit=coordinates.fit_reconstruction_rmse,
        reconstruction_rmse_tune=coordinates.tune_reconstruction_rmse,
        perts_fit=coordinates.perts_fit,
        perts_tune=coordinates.perts_tune,
        response_gene_ids=coordinates.response_gene_ids,
    )
    write_bytes_atomic(
        metadata_destination,
        model_json_bytes(coordinates.metadata),
    )
