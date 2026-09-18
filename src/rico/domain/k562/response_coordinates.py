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
from rico.solvers.randomized_svd import randomized_right_singular_vectors
from rico.solvers.ridge import encode_ridge, prepare_ridge_encoder


class ResponseCoordinateDiagnostics(BaseModel):
    """Record numerical and runtime diagnostics for one coordinate fit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["direct_cell_sparse_svd_ridge_rotation"] = (
        "direct_cell_sparse_svd_ridge_rotation"
    )
    component_count: int = Field(gt=0)
    coefficient_threshold: float = Field(ge=0.0)
    decoder_ridge: float = Field(gt=0.0)
    encoding_ridge: float = Field(gt=0.0)
    svd_oversample: int = Field(ge=0)
    svd_power_iterations: int = Field(ge=0)
    projected_rank: int = Field(gt=0)
    batch_rows: int = Field(gt=0)
    batch_count: int = Field(gt=0)
    coefficient_sparsity: float = Field(ge=0.0, le=1.0)
    response_program_subspace_alignment: float = Field(ge=0.0, le=1.0)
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
class _DecoderFit:
    """Hold the fitted decoder and its transfer diagnostics."""

    decoder: np.ndarray
    singular_values: np.ndarray
    projected_rank: int
    coefficient_sparsity: float
    input_transfer_count: int
    input_transfer_bytes: int


def _soft_threshold(
    values: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Shrink tensor magnitudes toward zero by one fixed threshold."""

    return torch.sign(values) * torch.clamp(
        torch.abs(values) - threshold,
        min=0.0,
    )


def _fit_decoder(
    residuals: np.ndarray,
    config: ResponseCoordinateConfig,
    *,
    device: str,
) -> _DecoderFit:
    """Fit a sparse coefficient basis and ridge decoder in bounded batches."""

    svd = randomized_right_singular_vectors(
        residuals,
        rank=config.component_count,
        oversample=config.svd_oversample,
        power_iterations=config.svd_power_iterations,
        batch_rows=config.batch_rows,
        random_seed=config.random_seed,
        device=device,
    )

    execution_device = torch.device(device)
    components = torch.as_tensor(
        svd.right_vectors,
        dtype=torch.float32,
        device=execution_device,
    )
    gram = torch.zeros(
        config.component_count,
        config.component_count,
        dtype=torch.float32,
        device=execution_device,
    )
    right_hand_side = torch.zeros(
        config.component_count,
        residuals.shape[1],
        dtype=torch.float32,
        device=execution_device,
    )
    zero_coefficients = 0
    coefficient_count = 0
    transfer_count = svd.input_transfer_count
    transfer_bytes = svd.input_transfer_bytes

    for start in range(0, residuals.shape[0], config.batch_rows):
        stop = min(start + config.batch_rows, residuals.shape[0])
        batch = np.asarray(
            residuals[start:stop],
            dtype=np.float32,
            order="C",
        )
        values = torch.as_tensor(batch, device=execution_device)
        coefficients = _soft_threshold(
            values @ components,
            config.coefficient_threshold,
        )
        gram += coefficients.T @ coefficients
        right_hand_side += coefficients.T @ values
        zero_coefficients += int(torch.count_nonzero(coefficients == 0.0).item())
        coefficient_count += coefficients.numel()
        transfer_count += 1
        transfer_bytes += int(batch.nbytes)

    identity = torch.eye(
        config.component_count,
        dtype=torch.float32,
        device=execution_device,
    )
    decoder = torch.linalg.solve(
        gram + config.decoder_ridge * identity,
        right_hand_side,
    ).T

    return _DecoderFit(
        decoder=decoder.detach().cpu().numpy().astype(np.float32, copy=False),
        singular_values=svd.singular_values,
        projected_rank=svd.projected_rank,
        coefficient_sparsity=zero_coefficients / coefficient_count,
        input_transfer_count=transfer_count,
        input_transfer_bytes=transfer_bytes,
    )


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
    projected_rank: int
    coefficient_sparsity: float
    response_program_subspace_alignment: float
    batch_count: int
    input_transfer_count: int
    input_transfer_bytes: int
    peak_device_memory_bytes: int
    elapsed_seconds: float


def _encode_cells(
    residuals: np.ndarray,
    decoder: np.ndarray,
    config: ResponseCoordinateConfig,
    *,
    device: str,
) -> tuple[np.ndarray, int, int, int]:
    """Encode residual cells against one prepared ridge decoder."""

    encoder = prepare_ridge_encoder(
        decoder,
        ridge=config.encoding_ridge,
        device=device,
    )
    coefficients = np.empty(
        (residuals.shape[0], config.component_count),
        dtype=np.float32,
    )
    batch_count = 0
    transfer_bytes = 0

    for start in range(0, residuals.shape[0], config.batch_rows):
        stop = min(start + config.batch_rows, residuals.shape[0])
        batch = np.asarray(
            residuals[start:stop],
            dtype=np.float32,
            order="C",
        )
        coefficients[start:stop] = encode_ridge(batch, encoder)
        batch_count += 1
        transfer_bytes += int(batch.nbytes)

    return coefficients, batch_count, batch_count + 1, transfer_bytes


def _fit_rotation(
    coefficients: np.ndarray,
    *,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate cell coefficients onto descending second-moment eigenvectors."""

    execution_device = torch.device(device)
    values = torch.as_tensor(
        coefficients,
        dtype=torch.float32,
        device=execution_device,
    )
    second_moment = (values.T @ values) / float(values.shape[0])
    eigenvalues, eigenvectors = torch.linalg.eigh(second_moment)
    order = torch.argsort(eigenvalues, descending=True)
    ordered_values = eigenvalues.index_select(0, order)
    rotation = eigenvectors.index_select(1, order).T.contiguous()
    rotated = values @ rotation.T

    return (
        rotation.detach().cpu().numpy().astype(np.float32, copy=False),
        rotated.detach().cpu().numpy().astype(np.float32, copy=False),
        ordered_values.detach().cpu().numpy().astype(np.float32, copy=False),
    )


def _subspace_alignment(
    left: np.ndarray,
    right: np.ndarray,
) -> float:
    """Measure mean principal-angle alignment between two column spaces."""

    left_basis = np.linalg.qr(np.asarray(left, dtype=np.float64))[0]
    right_basis = np.linalg.qr(np.asarray(right, dtype=np.float64))[0]
    singular_values = np.linalg.svd(
        left_basis.T @ right_basis,
        compute_uv=False,
    )
    return float(np.clip(singular_values.mean(), 0.0, 1.0))


def _fit_coordinates(
    inputs: _CoordinateInputs,
    config: ResponseCoordinateConfig,
    *,
    device: str,
) -> _CoordinateFit:
    """Fit, rotate, and diagnose response coordinates from validated inputs."""

    execution_device = torch.device(device)
    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
        torch.cuda.reset_peak_memory_stats(execution_device)

    started_at = perf_counter()
    decoder_fit = _fit_decoder(
        inputs.cellwise_residuals,
        config,
        device=device,
    )
    coefficients, batch_count, transfer_count, transfer_bytes = _encode_cells(
        inputs.cellwise_residuals,
        decoder_fit.decoder,
        config,
        device=device,
    )
    rotation, rotated_coefficients, eigenvalues = _fit_rotation(
        coefficients,
        device=device,
    )
    rotated_decoder = np.asarray(
        decoder_fit.decoder @ rotation.T,
        dtype=np.float32,
        order="C",
    )

    reconstruction_rmse = np.empty(
        inputs.cellwise_residuals.shape[0],
        dtype=np.float32,
    )
    for start in range(
        0,
        inputs.cellwise_residuals.shape[0],
        config.batch_rows,
    ):
        stop = min(
            start + config.batch_rows,
            inputs.cellwise_residuals.shape[0],
        )
        observed = np.asarray(
            inputs.cellwise_residuals[start:stop],
            dtype=np.float32,
            order="C",
        )
        reconstructed = np.asarray(
            rotated_coefficients[start:stop] @ rotated_decoder.T,
            dtype=np.float32,
        )
        reconstruction_rmse[start:stop] = np.sqrt(
            np.mean((observed - reconstructed) ** 2, axis=1)
        )

    peak_memory = 0
    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
        peak_memory = int(torch.cuda.max_memory_allocated(execution_device))

    return _CoordinateFit(
        decoder=decoder_fit.decoder,
        rotation=rotation,
        rotated_decoder=rotated_decoder,
        coefficients=coefficients,
        rotated_coefficients=rotated_coefficients,
        eigenvalues=eigenvalues,
        reconstruction_rmse=reconstruction_rmse,
        projected_rank=decoder_fit.projected_rank,
        coefficient_sparsity=decoder_fit.coefficient_sparsity,
        response_program_subspace_alignment=_subspace_alignment(
            decoder_fit.decoder,
            inputs.response_programs,
        ),
        batch_count=batch_count,
        input_transfer_count=(decoder_fit.input_transfer_count + transfer_count),
        input_transfer_bytes=(decoder_fit.input_transfer_bytes + transfer_bytes),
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
    if typed_array_sha256(residuals) != residual_metadata.cellwise_residuals_sha256:
        raise ValueError("cellwise residual bytes changed")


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
        coefficient_threshold=config.coefficient_threshold,
        decoder_ridge=config.decoder_ridge,
        encoding_ridge=config.encoding_ridge,
        svd_oversample=config.svd_oversample,
        svd_power_iterations=config.svd_power_iterations,
        projected_rank=fit.projected_rank,
        batch_rows=config.batch_rows,
        batch_count=fit.batch_count,
        coefficient_sparsity=fit.coefficient_sparsity,
        response_program_subspace_alignment=(fit.response_program_subspace_alignment),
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
