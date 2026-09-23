"""Reconstruct response-block definitions from ordered response programs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from sklearn.cluster import SpectralClustering

from rico.config import ResponseBlockConfig
from rico.domain.control_programs import write_deterministic_npz
from rico.domain.response_programs import ResponseProgramBankMetadata
from rico.files import write_bytes_atomic
from rico.hashing import ordered_strings_sha256, typed_array_sha256
from rico.serialization import model_json_bytes
from rico.types import RefitScope, refit_splits


class ResponseBlockParameters(BaseModel):
    """Record the historical transforms used to build one definition bundle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rotation: Literal["varimax"] = Field(
        default="varimax",
        description="Orthogonal rotation applied to the ordered response programs.",
    )
    rotation_device: str = Field(
        min_length=1,
        description="Execution device used for the historical varimax updates.",
    )
    rotation_precision: Literal["float32"] = Field(
        default="float32",
        description="Floating-point precision used by the parity varimax path.",
    )
    varimax_gamma: float = Field(
        ge=0.0,
        description="Orthomax gamma supplied to the varimax objective.",
    )
    varimax_max_iterations: int = Field(
        gt=0,
        description="Maximum singular-value updates permitted during varimax fitting.",
    )
    varimax_tolerance: float = Field(
        gt=0.0,
        description="Relative objective improvement required for another varimax update.",
    )
    graph: Literal["signed_pole_usage_correlation"] = Field(
        default="signed_pole_usage_correlation",
        description="Similarity calculation applied to rotated signed-pole coefficients.",
    )
    standard_deviation_epsilon: float = Field(
        gt=0.0,
        description="Stabilizer added to every signed-pole coefficient deviation.",
    )
    normalization_epsilon: float = Field(
        gt=0.0,
        description="Smallest column norm accepted by graph normalization.",
    )
    clustering: Literal["spectral_precomputed_kmeans"] = Field(
        default="spectral_precomputed_kmeans",
        description="Clustering procedure applied to the precomputed similarity graph.",
    )
    clustering_random_seed: int = Field(
        ge=0,
        description="Random seed used by spectral-clustering label assignment.",
    )
    clustering_initializations: int = Field(
        gt=0,
        description="K-means initializations used by spectral-clustering label assignment.",
    )
    semantic_membership: Literal["phase0_one_hot"] = Field(
        default="phase0_one_hot",
        description="Phase 0 semantic-map profile reconstructed from the hard labels.",
    )


class ResponseBlockMetadata(BaseModel):
    """Bind one response-block definition bundle to its ordered source bank."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = Field(
        default=1,
        description="Persisted response-block metadata schema version.",
    )
    parity_profile: Literal["phase0_usage_varimax"] = Field(
        default="phase0_usage_varimax",
        description="Historical definition profile reconstructed by this bundle.",
    )
    component_count: int = Field(
        gt=0,
        description="Ordered response-program dimensions entering the rotation.",
    )
    signed_pole_count: int = Field(
        gt=0,
        description="Positive and negative program poles represented by graph rows.",
    )
    block_count: int = Field(
        gt=1,
        description="Response blocks represented by labels and semantic-map columns.",
    )
    perturbation_count: int = Field(
        gt=0,
        description="Source perturbations represented by the response-program bank.",
    )
    refit_scope: RefitScope = "fit_and_tune"
    refit_row_count: int | None = Field(default=None, gt=0)
    program_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered 210-program axis.",
    )
    pole_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered positive-then-negative pole axis.",
    )
    perturbation_labels_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered fit-and-tune perturbation labels.",
    )
    response_gene_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered response-gene loading axis.",
    )
    split_labels_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the ordered fit-and-tune split labels.",
    )
    source_programs_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the response-program matrix consumed by reconstruction.",
    )
    source_coefficients_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the response coefficients consumed by reconstruction.",
    )
    rotation_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the reconstructed 210-dimensional varimax rotation.",
    )
    similarity_graph_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the reconstructed signed-pole similarity graph.",
    )
    hard_block_labels_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the reconstructed signed-pole hard block labels.",
    )
    semantic_block_map_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the reconstructed Phase 0 semantic block map.",
    )
    minimum_block_size: int = Field(
        gt=0,
        description="Smallest signed-pole membership count among fitted blocks.",
    )
    parameters: ResponseBlockParameters = Field(
        description="Exact transform and clustering parameters used by reconstruction.",
    )


@dataclass(frozen=True)
class ResponseBlockDefinitions:
    """Hold the ordered rotation, pole graph, block maps, and metadata."""

    program_ids: np.ndarray
    pole_ids: np.ndarray
    pole_program_indices: np.ndarray
    pole_signs: np.ndarray
    rotation: np.ndarray
    similarity_graph: np.ndarray
    hard_block_labels: np.ndarray
    semantic_block_map: np.ndarray
    metadata: ResponseBlockMetadata


@dataclass(frozen=True)
class _ResponseProgramArchive:
    """Hold the response-program arrays consumed by block reconstruction."""

    programs: np.ndarray
    coefficients: np.ndarray
    perturbation_labels: np.ndarray
    split_labels: np.ndarray
    response_gene_ids: np.ndarray


def _read_response_program_archive(path: Path) -> _ResponseProgramArchive:
    """Load the exact arrays required from one response-program bank."""
    required = {
        "programs",
        "coefficients",
        "reconstruction_rmse",
        "perturbation_labels",
        "split_labels",
        "response_gene_ids",
    }
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != required:
            raise ValueError("response-program archive has an unexpected schema")
        return _ResponseProgramArchive(
            programs=np.asarray(archive["programs"], dtype=np.float32, order="C"),
            coefficients=np.asarray(
                archive["coefficients"],
                dtype=np.float32,
                order="C",
            ),
            perturbation_labels=np.asarray(archive["perturbation_labels"]).astype(str),
            split_labels=np.asarray(archive["split_labels"]).astype(str),
            response_gene_ids=np.asarray(archive["response_gene_ids"]).astype(str),
        )


def _validate_input_shapes(
    archive: _ResponseProgramArchive,
    metadata: ResponseProgramBankMetadata,
    config: ResponseBlockConfig,
) -> None:
    """Reject source dimensions that differ from their declarations."""
    if metadata.component_count != config.component_count:
        raise ValueError("response-program rank differs from block configuration")
    if archive.programs.shape != (metadata.response_gene_count, config.component_count):
        raise ValueError("response-program matrix has the wrong shape")
    if archive.coefficients.shape != (
        metadata.perturbation_count,
        config.component_count,
    ):
        raise ValueError("response-coefficient matrix has the wrong shape")
    if archive.perturbation_labels.shape != (metadata.perturbation_count,):
        raise ValueError("response perturbation axis differs from metadata")
    if archive.split_labels.shape != archive.perturbation_labels.shape:
        raise ValueError("response split axis differs from the perturbation axis")
    if archive.response_gene_ids.shape != (metadata.response_gene_count,):
        raise ValueError("response-gene axis differs from metadata")


def _validate_input_values(
    archive: _ResponseProgramArchive,
    metadata: ResponseProgramBankMetadata,
) -> None:
    """Reject forbidden splits, nonfinite values, or changed matrix bytes."""
    expected_splits = np.asarray(
        ["fit"] * metadata.fit_perturbation_count
        + ["tune"] * metadata.tune_perturbation_count,
        dtype=str,
    )
    if not np.array_equal(archive.split_labels, expected_splits):
        raise ValueError("response blocks require contiguous ordered fit and tune rows")
    if not np.isfinite(archive.programs).all():
        raise ValueError("response programs must be finite")
    if not np.isfinite(archive.coefficients).all():
        raise ValueError("response coefficients must be finite")
    if typed_array_sha256(archive.programs) != metadata.programs_sha256:
        raise ValueError("response-program bytes changed")
    if typed_array_sha256(archive.coefficients) != metadata.coefficients_sha256:
        raise ValueError("response-coefficient bytes changed")


def _validate_input_axes(
    archive: _ResponseProgramArchive,
    metadata: ResponseProgramBankMetadata,
) -> None:
    """Reject any changed perturbation, split, or response-gene order."""
    perturbations = tuple(archive.perturbation_labels.tolist())
    if ordered_strings_sha256(perturbations) != metadata.perturbation_labels_sha256:
        raise ValueError("response perturbation order changed")
    splits = tuple(archive.split_labels.tolist())
    if ordered_strings_sha256(splits) != metadata.split_labels_sha256:
        raise ValueError("response split order changed")
    genes = tuple(archive.response_gene_ids.tolist())
    if ordered_strings_sha256(genes) != metadata.response_gene_ids_sha256:
        raise ValueError("response gene order changed")


def _validate_inputs(
    archive: _ResponseProgramArchive,
    metadata: ResponseProgramBankMetadata,
    config: ResponseBlockConfig,
) -> None:
    """Reject changed bytes, axes, dimensions, and non-fit/tune coefficients."""
    _validate_input_shapes(archive, metadata, config)
    _validate_input_values(archive, metadata)
    _validate_input_axes(archive, metadata)


def _fit_varimax(
    programs: np.ndarray,
    config: ResponseBlockConfig,
    *,
    device: str,
) -> np.ndarray:
    """Fit the historical float32 Torch varimax rotation."""
    execution_device = torch.device(device)
    if execution_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    values = torch.as_tensor(
        np.asarray(programs, dtype=np.float32),
        dtype=torch.float32,
        device=execution_device,
    )
    row_count, component_count = values.shape
    rotation = torch.eye(
        component_count,
        dtype=torch.float32,
        device=execution_device,
    )
    previous_objective = torch.tensor(
        0.0,
        dtype=torch.float32,
        device=execution_device,
    )
    for _ in range(config.varimax_max_iterations):
        projected = values @ rotation
        projected_cross = projected.T @ projected
        projected_diagonal = torch.diag(torch.diagonal(projected_cross))
        target = values.T @ (
            projected.pow(3)
            - (config.varimax_gamma / float(row_count)) * projected @ projected_diagonal
        )
        left, singular_values, right = torch.linalg.svd(target, full_matrices=False)
        rotation = left @ right
        objective = torch.sum(singular_values)
        converged = (previous_objective > 0.0) & (
            objective < previous_objective * (1.0 + config.varimax_tolerance)
        )
        if bool(converged.item()):
            break
        previous_objective = objective
    if execution_device.type == "cuda":
        torch.cuda.synchronize(execution_device)
    return rotation.detach().cpu().numpy().astype(np.float32, copy=False)


def _signed_poles(coefficients: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Return positive then negative channels for rotated coefficients."""
    rotated = np.asarray(coefficients @ rotation, dtype=np.float32)
    return np.concatenate(
        [np.maximum(rotated, 0.0), np.maximum(-rotated, 0.0)],
        axis=1,
    ).astype(np.float32)


def _similarity_graph(
    signed_poles: np.ndarray,
    config: ResponseBlockConfig,
) -> np.ndarray:
    """Build the Phase 0 correlation affinity over signed program poles."""
    centered = signed_poles - signed_poles.mean(axis=0, keepdims=True)
    standardized = centered / (
        signed_poles.std(axis=0, keepdims=True) + config.standard_deviation_epsilon
    )
    normalized = standardized / np.maximum(
        np.linalg.norm(standardized, axis=0, keepdims=True),
        config.normalization_epsilon,
    )
    graph = normalized.T @ normalized
    graph = 0.5 * (graph + graph.T)
    graph = np.clip(0.5 * (graph + 1.0), 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(graph, 1.0)
    return graph


def _cluster_graph(graph: np.ndarray, config: ResponseBlockConfig) -> np.ndarray:
    """Assign every signed pole to one historical spectral block."""
    labels = SpectralClustering(
        n_clusters=config.block_count,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=config.clustering_random_seed,
        n_init=config.clustering_initializations,
    ).fit_predict(np.asarray(graph, dtype=np.float64))
    return np.asarray(labels, dtype=np.int64)


def _semantic_map(labels: np.ndarray, block_count: int) -> np.ndarray:
    """Reconstruct the one-hot semantic map retained by the parity profile."""
    semantic = np.zeros((labels.shape[0], block_count), dtype=np.float32)
    semantic[np.arange(labels.shape[0]), labels] = 1.0
    return semantic


def build_response_block_definitions(
    response_program_bank_path: Path,
    response_program_metadata_path: Path,
    config: ResponseBlockConfig,
    *,
    device: str = "cuda",
) -> ResponseBlockDefinitions:
    """Reconstruct all Phase 0 response-block definitions from one source bank."""
    metadata = ResponseProgramBankMetadata.model_validate_json(
        response_program_metadata_path.read_text(encoding="utf-8")
    )
    archive = _read_response_program_archive(response_program_bank_path)
    _validate_inputs(archive, metadata, config)

    rotation = _fit_varimax(archive.programs, config, device=device)
    allowed = set(refit_splits(config.refit_scope))
    refit_mask = np.asarray(
        [str(split) in allowed for split in archive.split_labels],
        dtype=bool,
    )
    if not np.any(refit_mask):
        raise ValueError("response-block refit scope selected no coefficient rows")
    signed_poles = _signed_poles(archive.coefficients[refit_mask], rotation)
    similarity_graph = _similarity_graph(signed_poles, config)
    hard_block_labels = _cluster_graph(similarity_graph, config)
    semantic_block_map = _semantic_map(hard_block_labels, config.block_count)

    program_ids = np.asarray(
        [f"program_{index:03d}" for index in range(config.component_count)],
        dtype=str,
    )
    pole_ids = np.asarray(
        [f"program_{index:03d}" for index in range(config.component_count * 2)],
        dtype=str,
    )
    pole_program_indices = np.tile(np.arange(config.component_count, dtype=np.int64), 2)
    pole_signs = np.concatenate(
        [
            np.ones(config.component_count, dtype=np.int8),
            -np.ones(config.component_count, dtype=np.int8),
        ]
    )
    counts = np.bincount(hard_block_labels, minlength=config.block_count)
    output_metadata = ResponseBlockMetadata(
        component_count=config.component_count,
        signed_pole_count=config.component_count * 2,
        block_count=config.block_count,
        perturbation_count=metadata.perturbation_count,
        refit_scope=config.refit_scope,
        refit_row_count=int(refit_mask.sum()),
        program_ids_sha256=ordered_strings_sha256(tuple(program_ids.tolist())),
        pole_ids_sha256=ordered_strings_sha256(tuple(pole_ids.tolist())),
        perturbation_labels_sha256=metadata.perturbation_labels_sha256,
        response_gene_ids_sha256=metadata.response_gene_ids_sha256,
        split_labels_sha256=metadata.split_labels_sha256,
        source_programs_sha256=metadata.programs_sha256,
        source_coefficients_sha256=metadata.coefficients_sha256,
        rotation_sha256=typed_array_sha256(rotation),
        similarity_graph_sha256=typed_array_sha256(similarity_graph),
        hard_block_labels_sha256=typed_array_sha256(hard_block_labels),
        semantic_block_map_sha256=typed_array_sha256(semantic_block_map),
        minimum_block_size=int(counts.min()),
        parameters=ResponseBlockParameters(
            rotation_device=str(torch.device(device)),
            varimax_gamma=config.varimax_gamma,
            varimax_max_iterations=config.varimax_max_iterations,
            varimax_tolerance=config.varimax_tolerance,
            standard_deviation_epsilon=config.standard_deviation_epsilon,
            normalization_epsilon=config.normalization_epsilon,
            clustering_random_seed=config.clustering_random_seed,
            clustering_initializations=config.clustering_initializations,
        ),
    )
    return ResponseBlockDefinitions(
        program_ids=program_ids,
        pole_ids=pole_ids,
        pole_program_indices=pole_program_indices,
        pole_signs=pole_signs,
        rotation=rotation,
        similarity_graph=similarity_graph,
        hard_block_labels=hard_block_labels,
        semantic_block_map=semantic_block_map,
        metadata=output_metadata,
    )


def write_response_block_definitions(
    destination: Path,
    metadata_destination: Path,
    definitions: ResponseBlockDefinitions,
) -> None:
    """Write response-block definition arrays and metadata deterministically."""
    write_deterministic_npz(
        destination,
        program_ids=definitions.program_ids,
        pole_ids=definitions.pole_ids,
        pole_program_indices=definitions.pole_program_indices,
        pole_signs=definitions.pole_signs,
        rotation=definitions.rotation,
        similarity_graph=definitions.similarity_graph,
        hard_block_labels=definitions.hard_block_labels,
        semantic_block_map=definitions.semantic_block_map,
    )
    write_bytes_atomic(metadata_destination, model_json_bytes(definitions.metadata))
