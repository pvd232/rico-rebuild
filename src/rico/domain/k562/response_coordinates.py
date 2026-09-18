"""Fit and persist cell-level response coordinates from matched-control residuals."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from rico.config import ResponseCoordinateConfig
from rico.domain.k562.control_programs import write_deterministic_npz
from rico.domain.k562.response_programs import ResponseProgramBankMetadata
from rico.domain.k562.transport_residuals import MatchedControlResidualMetadata
from rico.files import write_bytes_atomic
from rico.hashing import ordered_strings_sha256, typed_array_sha256
from rico.serialization import model_json_bytes


class ResponseCoordinateDiagnostics(BaseModel):
    """Record numerical and runtime diagnostics for one coordinate fit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["persisted_decoder_ridge_rotation"] = (
        "persisted_decoder_ridge_rotation"
    )
    component_count: int = Field(gt=0)
    encoding_ridge: float = Field(gt=0.0)
    coefficient_sparsity: float = Field(ge=0.0, le=1.0)
    mean_reconstruction_rmse: float = Field(ge=0.0)
    maximum_reconstruction_rmse: float = Field(ge=0.0)
    device: str = Field(min_length=1)
    precision: Literal["float32"] = "float32"
    input_transfer_count: int = Field(gt=0)
    input_transfer_bytes: int = Field(gt=0)
    peak_device_memory_bytes: int = Field(ge=0)
    elapsed_seconds: float = Field(gt=0.0)


class ResponseCoordinateMetadata(BaseModel):
    """Bind a response-coordinate artifact to its ordered inputs and outputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    fitted_splits: tuple[Literal["fit", "tune"], ...] = ("fit", "tune")
    cell_count: int = Field(gt=0)
    response_gene_count: int = Field(gt=0)
    component_count: int = Field(gt=0)
    cell_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    perturbation_labels_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_labels_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    response_gene_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_cellwise_residuals_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_response_programs_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decoder_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rotation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rotated_decoder_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    coefficients_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rotated_coefficients_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    eigenvalues_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reconstruction_rmse_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    diagnostics: ResponseCoordinateDiagnostics


@dataclass(frozen=True)
class ResponseCoordinates:
    """Hold fitted decoders, cell coordinates, axes, and immutable metadata."""

    decoder: np.ndarray
    rotation: np.ndarray
    rotated_decoder: np.ndarray
    coefficients: np.ndarray
    rotated_coefficients: np.ndarray
    eigenvalues: np.ndarray
    reconstruction_rmse: np.ndarray
    cell_ids: np.ndarray
    perturbation_labels: np.ndarray
    split_labels: np.ndarray
    response_gene_ids: np.ndarray
    metadata: ResponseCoordinateMetadata


@dataclass(frozen=True)
class _CoordinateInputs:
    """Hold validated arrays and metadata consumed by coordinate fitting."""

    cellwise_residuals: np.ndarray
    cell_ids: np.ndarray
    perturbation_labels: np.ndarray
    split_labels: np.ndarray
    response_gene_ids: np.ndarray
    response_programs: np.ndarray
    residual_metadata: MatchedControlResidualMetadata
    program_metadata: ResponseProgramBankMetadata


@dataclass(frozen=True)
class _CoordinateFit:
    """Hold every numerical result and diagnostic from coordinate fitting."""

    decoder: np.ndarray
    rotation: np.ndarray
    rotated_decoder: np.ndarray
    coefficients: np.ndarray
    rotated_coefficients: np.ndarray
    eigenvalues: np.ndarray
    reconstruction_rmse: np.ndarray
    coefficient_sparsity: float
    input_transfer_count: int
    input_transfer_bytes: int
    peak_device_memory_bytes: int
    elapsed_seconds: float


def _fit_coordinates(
    inputs: _CoordinateInputs,
    config: ResponseCoordinateConfig,
    *,
    device: str,
) -> _CoordinateFit:
    """Encode and rotate all cell residuals on one resident device surface."""

    execution_device = torch.device(device)
    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
        torch.cuda.reset_peak_memory_stats(execution_device)

    started_at = perf_counter()
    residuals = torch.as_tensor(
        np.asarray(inputs.cellwise_residuals, dtype=np.float32, order="C"),
        device=execution_device,
    )
    decoder = torch.as_tensor(
        inputs.response_programs,
        dtype=torch.float32,
        device=execution_device,
    )
    encoding_basis = decoder - decoder.mean(dim=0, keepdim=True)
    gram = encoding_basis.T @ encoding_basis
    identity = torch.eye(gram.shape[0], dtype=decoder.dtype, device=execution_device)
    projection = encoding_basis @ torch.linalg.solve(
        gram + config.encoding_ridge * identity,
        identity,
    )
    coefficients = residuals @ projection
    second_moment = coefficients.T @ coefficients / coefficients.shape[0]
    eigenvalues, eigenvectors = torch.linalg.eigh(second_moment)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues.index_select(0, order)
    rotation = eigenvectors.index_select(1, order).T.contiguous()
    rotated_coefficients = coefficients @ rotation.T
    rotated_decoder = decoder @ rotation.T
    reconstruction_rmse = torch.sqrt(
        (residuals - rotated_coefficients @ rotated_decoder.T).square().mean(dim=1)
    )

    peak_memory = 0
    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
        peak_memory = int(torch.cuda.max_memory_allocated(execution_device))

    return _CoordinateFit(
        decoder=decoder.detach().cpu().numpy().astype(np.float32, copy=False),
        rotation=rotation.detach().cpu().numpy().astype(np.float32, copy=False),
        rotated_decoder=(
            rotated_decoder.detach().cpu().numpy().astype(np.float32, copy=False)
        ),
        coefficients=(
            coefficients.detach().cpu().numpy().astype(np.float32, copy=False)
        ),
        rotated_coefficients=(
            rotated_coefficients.detach().cpu().numpy().astype(np.float32, copy=False)
        ),
        eigenvalues=(eigenvalues.detach().cpu().numpy().astype(np.float32, copy=False)),
        reconstruction_rmse=(
            reconstruction_rmse.detach().cpu().numpy().astype(np.float32, copy=False)
        ),
        coefficient_sparsity=float((coefficients == 0.0).float().mean().item()),
        input_transfer_count=2,
        input_transfer_bytes=int(
            inputs.cellwise_residuals.nbytes + inputs.response_programs.nbytes
        ),
        peak_device_memory_bytes=peak_memory,
        elapsed_seconds=perf_counter() - started_at,
    )


@dataclass(frozen=True)
class _ResidualCoordinateArchive:
    """Hold coordinate axes loaded from the residual summary archive."""

    cell_ids: np.ndarray
    perturbation_labels: np.ndarray
    split_labels: np.ndarray
    response_gene_ids: np.ndarray


@dataclass(frozen=True)
class _ResponseProgramArchive:
    """Hold response programs and their ordered gene axis."""

    programs: np.ndarray
    response_gene_ids: np.ndarray


def _read_residual_coordinate_archive(path: Path) -> _ResidualCoordinateArchive:
    """Load coordinate axes from the matched-control residual archive."""
    with np.load(path, allow_pickle=False) as archive:
        return _ResidualCoordinateArchive(
            cell_ids=np.asarray(archive["residual_cell_ids"]).astype(str),
            perturbation_labels=np.asarray(
                archive["residual_cell_perturbation_labels"]
            ).astype(str),
            split_labels=np.asarray(archive["residual_cell_split_labels"]).astype(str),
            response_gene_ids=np.asarray(archive["response_gene_ids"]).astype(str),
        )


def _read_response_program_archive(path: Path) -> _ResponseProgramArchive:
    """Load the response-program matrix and its ordered gene axis."""
    with np.load(path, allow_pickle=False) as archive:
        return _ResponseProgramArchive(
            programs=np.asarray(archive["programs"], dtype=np.float32, order="C"),
            response_gene_ids=np.asarray(archive["response_gene_ids"]).astype(str),
        )


def _validate_coordinate_shapes(
    residuals: np.ndarray,
    archive: _ResidualCoordinateArchive,
    programs: _ResponseProgramArchive,
    metadata: MatchedControlResidualMetadata,
    config: ResponseCoordinateConfig,
) -> None:
    """Reject arrays whose dimensions do not match their declared axes."""
    expected_cell_shape = (metadata.residual_cell_count, metadata.response_gene_count)
    if residuals.shape != expected_cell_shape:
        raise ValueError("cellwise residual shape differs from metadata")
    if archive.cell_ids.shape != (metadata.residual_cell_count,):
        raise ValueError("residual cell axis differs from metadata")
    if archive.perturbation_labels.shape != archive.cell_ids.shape:
        raise ValueError("cell perturbation labels differ from the cell axis")
    if archive.split_labels.shape != archive.cell_ids.shape:
        raise ValueError("cell split labels differ from the cell axis")
    if archive.response_gene_ids.shape != (metadata.response_gene_count,):
        raise ValueError("response gene axis differs from metadata")
    if programs.programs.shape != (
        metadata.response_gene_count,
        config.component_count,
    ):
        raise ValueError("response-program bank has the wrong shape")


def _validate_coordinate_identity(
    residuals: np.ndarray,
    archive: _ResidualCoordinateArchive,
    programs: _ResponseProgramArchive,
    residual_metadata: MatchedControlResidualMetadata,
    program_metadata: ResponseProgramBankMetadata,
    config: ResponseCoordinateConfig,
) -> None:
    """Reject changed bytes, axes, splits, or component counts."""
    if set(archive.split_labels.tolist()) != {"fit", "tune"}:
        raise ValueError("response coordinates may use only fit and tune cells")
    if not np.array_equal(archive.response_gene_ids, programs.response_gene_ids):
        raise ValueError("response-program and residual gene axes differ")
    if program_metadata.component_count != config.component_count:
        raise ValueError("response-program rank differs from coordinate rank")
    if (
        residual_metadata.response_gene_ids_sha256
        != program_metadata.response_gene_ids_sha256
    ):
        raise ValueError("response-program and residual gene digests differ")
    _validate_residual_identity(residuals, archive, residual_metadata)
    _validate_program_identity(programs, program_metadata)


def _validate_residual_identity(
    residuals: np.ndarray,
    archive: _ResidualCoordinateArchive,
    metadata: MatchedControlResidualMetadata,
) -> None:
    """Authenticate the cell surface and each ordered residual axis."""
    if typed_array_sha256(residuals) != metadata.cellwise_residuals_sha256:
        raise ValueError("cellwise residual bytes changed")
    if (
        ordered_strings_sha256(tuple(archive.cell_ids.tolist()))
        != metadata.residual_cell_ids_sha256
    ):
        raise ValueError("residual cell order changed")
    if (
        ordered_strings_sha256(tuple(archive.perturbation_labels.tolist()))
        != metadata.residual_cell_perturbation_labels_sha256
    ):
        raise ValueError("residual-cell perturbation order changed")
    if (
        ordered_strings_sha256(tuple(archive.split_labels.tolist()))
        != metadata.residual_cell_split_labels_sha256
    ):
        raise ValueError("residual-cell split order changed")
    if (
        ordered_strings_sha256(tuple(archive.response_gene_ids.tolist()))
        != metadata.response_gene_ids_sha256
    ):
        raise ValueError("residual response-gene order changed")


def _validate_program_identity(
    programs: _ResponseProgramArchive,
    metadata: ResponseProgramBankMetadata,
) -> None:
    """Authenticate the response decoder and its ordered gene axis."""
    if typed_array_sha256(programs.programs) != metadata.programs_sha256:
        raise ValueError("response-program values changed")
    if (
        ordered_strings_sha256(tuple(programs.response_gene_ids.tolist()))
        != metadata.response_gene_ids_sha256
    ):
        raise ValueError("response-program gene order changed")


def _load_coordinate_inputs(
    residual_archive_path: Path,
    residual_cells_path: Path,
    residual_metadata_path: Path,
    response_program_bank_path: Path,
    response_program_metadata_path: Path,
    config: ResponseCoordinateConfig,
) -> _CoordinateInputs:
    """Load and validate every artifact consumed by coordinate fitting."""
    residual_metadata = MatchedControlResidualMetadata.model_validate_json(
        residual_metadata_path.read_text(encoding="utf-8")
    )
    program_metadata = ResponseProgramBankMetadata.model_validate_json(
        response_program_metadata_path.read_text(encoding="utf-8")
    )

    residual_archive = _read_residual_coordinate_archive(residual_archive_path)
    program_archive = _read_response_program_archive(response_program_bank_path)
    cellwise_residuals = np.load(
        residual_cells_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    _validate_coordinate_shapes(
        cellwise_residuals,
        residual_archive,
        program_archive,
        residual_metadata,
        config,
    )
    _validate_coordinate_identity(
        cellwise_residuals,
        residual_archive,
        program_archive,
        residual_metadata,
        program_metadata,
        config,
    )

    return _CoordinateInputs(
        cellwise_residuals=cellwise_residuals,
        cell_ids=residual_archive.cell_ids,
        perturbation_labels=residual_archive.perturbation_labels,
        split_labels=residual_archive.split_labels,
        response_gene_ids=residual_archive.response_gene_ids,
        response_programs=program_archive.programs,
        residual_metadata=residual_metadata,
        program_metadata=program_metadata,
    )


def build_response_coordinates(
    residual_archive_path: Path,
    residual_cells_path: Path,
    residual_metadata_path: Path,
    response_program_bank_path: Path,
    response_program_metadata_path: Path,
    config: ResponseCoordinateConfig,
    *,
    device: str = "cuda",
) -> ResponseCoordinates:
    """Build response coordinates and bind them to validated source artifacts."""

    inputs = _load_coordinate_inputs(
        residual_archive_path,
        residual_cells_path,
        residual_metadata_path,
        response_program_bank_path,
        response_program_metadata_path,
        config,
    )
    fit = _fit_coordinates(inputs, config, device=device)

    diagnostics = ResponseCoordinateDiagnostics(
        component_count=config.component_count,
        encoding_ridge=config.encoding_ridge,
        coefficient_sparsity=fit.coefficient_sparsity,
        mean_reconstruction_rmse=float(fit.reconstruction_rmse.mean()),
        maximum_reconstruction_rmse=float(fit.reconstruction_rmse.max()),
        device=device,
        input_transfer_count=fit.input_transfer_count,
        input_transfer_bytes=fit.input_transfer_bytes,
        peak_device_memory_bytes=fit.peak_device_memory_bytes,
        elapsed_seconds=fit.elapsed_seconds,
    )
    metadata = ResponseCoordinateMetadata(
        cell_count=int(inputs.cell_ids.shape[0]),
        response_gene_count=int(inputs.response_gene_ids.shape[0]),
        component_count=config.component_count,
        cell_ids_sha256=ordered_strings_sha256(tuple(inputs.cell_ids.tolist())),
        perturbation_labels_sha256=ordered_strings_sha256(
            tuple(inputs.perturbation_labels.tolist())
        ),
        split_labels_sha256=ordered_strings_sha256(tuple(inputs.split_labels.tolist())),
        response_gene_ids_sha256=ordered_strings_sha256(
            tuple(inputs.response_gene_ids.tolist())
        ),
        source_cellwise_residuals_sha256=(
            inputs.residual_metadata.cellwise_residuals_sha256
        ),
        source_response_programs_sha256=(inputs.program_metadata.programs_sha256),
        decoder_sha256=typed_array_sha256(fit.decoder),
        rotation_sha256=typed_array_sha256(fit.rotation),
        rotated_decoder_sha256=typed_array_sha256(fit.rotated_decoder),
        coefficients_sha256=typed_array_sha256(fit.coefficients),
        rotated_coefficients_sha256=typed_array_sha256(fit.rotated_coefficients),
        eigenvalues_sha256=typed_array_sha256(fit.eigenvalues),
        reconstruction_rmse_sha256=typed_array_sha256(fit.reconstruction_rmse),
        diagnostics=diagnostics,
    )
    return ResponseCoordinates(
        decoder=fit.decoder,
        rotation=fit.rotation,
        rotated_decoder=fit.rotated_decoder,
        coefficients=fit.coefficients,
        rotated_coefficients=fit.rotated_coefficients,
        eigenvalues=fit.eigenvalues,
        reconstruction_rmse=fit.reconstruction_rmse,
        cell_ids=inputs.cell_ids,
        perturbation_labels=inputs.perturbation_labels,
        split_labels=inputs.split_labels,
        response_gene_ids=inputs.response_gene_ids,
        metadata=metadata,
    )


def write_response_coordinates(
    destination: Path,
    metadata_destination: Path,
    coordinates: ResponseCoordinates,
) -> None:
    """Write response-coordinate arrays and metadata deterministically."""

    write_deterministic_npz(
        destination,
        decoder=coordinates.decoder,
        rotation=coordinates.rotation,
        rotated_decoder=coordinates.rotated_decoder,
        coefficients=coordinates.coefficients,
        rotated_coefficients=coordinates.rotated_coefficients,
        eigenvalues=coordinates.eigenvalues,
        reconstruction_rmse=coordinates.reconstruction_rmse,
        cell_ids=coordinates.cell_ids,
        perturbation_labels=coordinates.perturbation_labels,
        split_labels=coordinates.split_labels,
        response_gene_ids=coordinates.response_gene_ids,
    )
    write_bytes_atomic(
        metadata_destination,
        model_json_bytes(coordinates.metadata),
    )
