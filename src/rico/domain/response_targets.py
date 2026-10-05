"""Build the shared K562 model targets without exposing hold responses to fitting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from numpy.lib.npyio import NpzFile
from pydantic import BaseModel, ConfigDict, Field

from rico.config import ResponseTargetBundleConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.atlas import read_slim_atlas_metadata
from rico.domain.control_programs import (
    ControlProgramBankMetadata,
    write_deterministic_npz,
)
from rico.domain.control_state import (
    ControlStateMetadata,
    PerturbationSplitOrder,
    read_perturbation_split_order,
)
from rico.domain.ctrl19_holdout import Ctrl19HoldoutMetadata
from rico.domain.gene_panels import ControlProgramPanel, ResponseProgramPanel
from rico.domain.matched_control_residuals import MatchedControlResidualMetadata
from rico.domain.response_programs import ResponseProgramBankMetadata
from rico.files import write_bytes_atomic
from rico.hashing import (
    ordered_strings_sha256,
    sha256_bytes,
    sha256_file,
    typed_array_sha256,
)
from rico.serialization import model_json_bytes
from rico.types import RefitScope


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


class ResponseCoordinateDiagnostics(BaseModel):
    """Persisted schema for legacy coordinate metadata consumed by frozen bundles."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["persisted_decoder_ridge"] = "persisted_decoder_ridge"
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
    """Schema retained only to validate already-produced response bundles."""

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
    coefficients_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    eigenvalues_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reconstruction_rmse_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    diagnostics: ResponseCoordinateDiagnostics


class SourceArtifactIdentity(BaseModel):
    """Record one exact artifact consumed by the bundle producer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(gt=0)


class ExecutionProfileIdentity(BaseModel):
    """Bind one response operation to the metadata that records its execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str = Field(min_length=1)
    metadata_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    method: str = Field(min_length=1)
    device: str = Field(min_length=1)
    precision: str = Field(min_length=1)


class RidgeCandidate(BaseModel):
    """Record one fit-only ridge penalty and its tune correlation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    penalty: float = Field(gt=0.0)
    tune_row_correlation: float = Field(ge=-1.0, le=1.0)


class HoldShiftRidgeDiagnostics(BaseModel):
    """Prove that hold shift used control-state rows and only fit/tune responses."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["control_state_ridge_fit_tune_selected"] = (
        "control_state_ridge_fit_tune_selected"
    )
    refit_scope: RefitScope = "fit_and_tune"
    fit_response_rows: int = Field(gt=0)
    tune_response_rows: int = Field(gt=0)
    hold_response_rows: Literal[0] = 0
    control_state_component_count: int = Field(gt=0)
    selected_penalty: float = Field(gt=0.0)
    selected_tune_row_correlation: float = Field(ge=-1.0, le=1.0)
    candidates: tuple[RidgeCandidate, ...] = Field(min_length=1)


class ResponseTargetBaseMetadata(BaseModel):
    """Bind preliminary training targets, scoring truth, axes, and producers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    base_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    scoring_surface: Literal["global_control_log1p_cp10k_pearson_delta"] = (
        "global_control_log1p_cp10k_pearson_delta"
    )
    training_surface: Literal["ctrl19_matched_fit_tune"] = "ctrl19_matched_fit_tune"
    fit_perturbation_count: int = Field(gt=0)
    tune_perturbation_count: int = Field(gt=0)
    hold_perturbation_count: int = Field(gt=0)
    canonical_cell_count: int = Field(gt=0)
    control_gene_count: int = Field(gt=0)
    response_gene_count: int = Field(gt=0)
    coordinate_count: int = Field(gt=0)
    control_coefficient_projection: Literal["centered_response_decoder_ridge"] = (
        "centered_response_decoder_ridge"
    )
    control_coefficient_projection_ridge: float = Field(default=1.0e-3, gt=0.0)
    canonical_cell_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    control_gene_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    response_gene_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    fit_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tune_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    hold_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_array_sha256: dict[str, str]
    scoring_array_sha256: dict[str, str]
    source_artifacts: tuple[SourceArtifactIdentity, ...] = Field(min_length=1)
    execution_profiles: tuple[ExecutionProfileIdentity, ...] = Field(min_length=1)
    fit_target_identity_maximum_absolute_error: float = Field(ge=0.0)
    tune_target_identity_maximum_absolute_error: float = Field(ge=0.0)


class ResponseTargetBundleMetadata(BaseModel):
    """Bind the final hold-enriched target bundle to its preliminary base."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    bundle_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_metadata: ResponseTargetBaseMetadata
    scoring_surface: Literal["global_control_log1p_cp10k_pearson_delta"] = (
        "global_control_log1p_cp10k_pearson_delta"
    )
    training_surface: Literal["ctrl19_matched_fit_tune"] = "ctrl19_matched_fit_tune"
    model_consumers: tuple[Literal["hopfield", "mil"], ...] = (
        "hopfield",
        "mil",
    )
    training_array_sha256: dict[str, str]
    source_artifacts: tuple[SourceArtifactIdentity, ...] = Field(min_length=1)
    ctrl19_holdout: Ctrl19HoldoutMetadata
    hold_shift_ridge: HoldShiftRidgeDiagnostics


@dataclass(frozen=True)
class ResponseTargetBase:
    """Carry preliminary training targets and isolated PearsonDelta truth."""

    training_arrays: dict[str, np.ndarray]
    scoring_arrays: dict[str, np.ndarray]
    metadata: ResponseTargetBaseMetadata


@dataclass(frozen=True)
class ResponseTargetBundle:
    """Carry the final training artifact after legal hold-shift enrichment."""

    training_arrays: dict[str, np.ndarray]
    metadata: ResponseTargetBundleMetadata


@dataclass(frozen=True)
class _MatchedTargets:
    """Carry ordered matched-control targets and their source metadata."""

    fit: np.ndarray
    tune: np.ndarray
    control_fit: np.ndarray
    control_tune: np.ndarray
    metadata: MatchedControlResidualMetadata


@dataclass(frozen=True)
class _CoordinateTargets:
    """Carry perturbation means in the direct response-coordinate system."""

    fit: np.ndarray
    tune: np.ndarray
    decoder: np.ndarray
    block_decoder: np.ndarray
    metadata: ResponseCoordinateMetadata


@dataclass(frozen=True)
class _GlobalTruth:
    """Carry global-control deltas and counts for all benchmark splits."""

    fit: np.ndarray
    tune: np.ndarray
    hold: np.ndarray
    fit_counts: np.ndarray
    tune_counts: np.ndarray
    hold_counts: np.ndarray
    cell_count: int
    cell_ids_sha256: str


@dataclass(frozen=True)
class _Descriptors:
    """Carry raw ctrl19 rows in benchmark split order."""

    fit: np.ndarray
    tune: np.ndarray
    hold: np.ndarray
    metadata: Ctrl19HoldoutMetadata


def _read_json(path: Path) -> dict[str, object]:
    """Read one JSON object and reject every other root value."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"metadata is not a JSON object: {path}")
    return payload


def _source_identity(name: str, path: Path) -> SourceArtifactIdentity:
    """Record the exact bytes of one resolved stage input."""
    return SourceArtifactIdentity(
        name=name,
        sha256=sha256_file(path),
        bytes=path.stat().st_size,
    )


def _require_archive_schema(
    archive: NpzFile,
    expected: set[str],
    *,
    label: str,
) -> None:
    """Reject missing or extra arrays at a producer boundary."""
    if set(archive.files) != expected:
        raise ValueError(f"{label} archive has an unexpected schema")


def _require_array_digest(
    archive: NpzFile,
    name: str,
    expected_sha256: str,
    *,
    label: str,
) -> None:
    """Reject one producer array whose typed bytes differ from metadata."""
    if typed_array_sha256(np.asarray(archive[name])) != expected_sha256:
        raise ValueError(f"{label} {name} bytes changed")


def _require_string_axis_digest(
    archive: NpzFile,
    name: str,
    expected_sha256: str,
    *,
    label: str,
) -> None:
    """Reject one ordered string axis whose digest differs from metadata."""
    values = tuple(np.asarray(archive[name]).astype(str).tolist())
    if ordered_strings_sha256(values) != expected_sha256:
        raise ValueError(f"{label} {name} order changed")


def _validate_archive_identity(
    path: Path,
    *,
    label: str,
    expected_keys: set[str],
    array_digests: tuple[tuple[str, str], ...],
    string_axis_digests: tuple[tuple[str, str], ...],
) -> None:
    """Validate one archive's schema, numeric arrays, and ordered string axes."""
    with np.load(path, allow_pickle=False) as archive:
        _require_archive_schema(archive, expected_keys, label=label)
        for name, digest in array_digests:
            _require_array_digest(archive, name, digest, label=label)
        for name, digest in string_axis_digests:
            _require_string_axis_digest(archive, name, digest, label=label)


def _validate_bound_sources(
    *,
    control_program_bank: Path,
    control_metadata: ControlProgramBankMetadata,
    control_state: Path,
    state_metadata: ControlStateMetadata,
    response_program_bank: Path,
    response_metadata: ResponseProgramBankMetadata,
    response_block_definitions: Path,
    response_block_definitions_metadata: Path,
    matched_metadata: MatchedControlResidualMetadata,
    coordinate_metadata: ResponseCoordinateMetadata,
    response_gene_ids_sha256: str,
) -> ResponseBlockMetadata:
    """Resolve each persisted intermediate to the metadata that produced it."""
    _validate_archive_identity(
        control_program_bank,
        label="control-program bank",
        expected_keys={
            "programs",
            "programs_all",
            "cluster_assignments",
            "run_coverage",
            "reconstruction_coefficients",
            "reconstruction_rmse",
            "cell_ids",
            "gene_ids",
        },
        array_digests=(
            ("programs", control_metadata.programs_sha256),
            ("programs_all", control_metadata.programs_all_sha256),
            ("cluster_assignments", control_metadata.cluster_assignments_sha256),
            (
                "reconstruction_coefficients",
                control_metadata.reconstruction_coefficients_sha256,
            ),
            ("reconstruction_rmse", control_metadata.reconstruction_rmse_sha256),
        ),
        string_axis_digests=(
            ("cell_ids", control_metadata.control_cell_ids_sha256),
            ("gene_ids", control_metadata.control_gene_ids_sha256),
        ),
    )
    _validate_archive_identity(
        control_state,
        label="control-state",
        expected_keys={
            "coefficients",
            "reconstruction_rmse",
            "cell_ids",
            "gene_ids",
            "perturbation_labels",
            "split_labels",
        },
        array_digests=(
            ("coefficients", state_metadata.coefficients_sha256),
            ("reconstruction_rmse", state_metadata.reconstruction_rmse_sha256),
        ),
        string_axis_digests=(
            ("cell_ids", state_metadata.cell_ids_sha256),
            ("gene_ids", state_metadata.gene_ids_sha256),
            (
                "perturbation_labels",
                state_metadata.perturbation_labels_sha256,
            ),
            ("split_labels", state_metadata.split_labels_sha256),
        ),
    )
    _validate_archive_identity(
        response_program_bank,
        label="response-program bank",
        expected_keys={
            "programs",
            "coefficients",
            "reconstruction_rmse",
            "perturbation_labels",
            "split_labels",
            "response_gene_ids",
        },
        array_digests=(
            ("programs", response_metadata.programs_sha256),
            ("coefficients", response_metadata.coefficients_sha256),
            (
                "reconstruction_rmse",
                response_metadata.reconstruction_rmse_sha256,
            ),
        ),
        string_axis_digests=(
            (
                "perturbation_labels",
                response_metadata.perturbation_labels_sha256,
            ),
            ("split_labels", response_metadata.split_labels_sha256),
            ("response_gene_ids", response_metadata.response_gene_ids_sha256),
        ),
    )

    block_metadata = ResponseBlockMetadata.model_validate_json(
        response_block_definitions_metadata.read_text(encoding="utf-8")
    )
    _validate_archive_identity(
        response_block_definitions,
        label="response-block definitions",
        expected_keys={
            "program_ids",
            "pole_ids",
            "pole_program_indices",
            "pole_signs",
            "rotation",
            "similarity_graph",
            "hard_block_labels",
            "semantic_block_map",
        },
        array_digests=(
            ("rotation", block_metadata.rotation_sha256),
            ("similarity_graph", block_metadata.similarity_graph_sha256),
            ("hard_block_labels", block_metadata.hard_block_labels_sha256),
            ("semantic_block_map", block_metadata.semantic_block_map_sha256),
        ),
        string_axis_digests=(
            ("program_ids", block_metadata.program_ids_sha256),
            ("pole_ids", block_metadata.pole_ids_sha256),
        ),
    )

    if state_metadata.program_bank_sha256 != control_metadata.programs_sha256:
        raise ValueError("control state and control-program bank identities differ")
    if (
        matched_metadata.control_state_coefficients_sha256
        != state_metadata.coefficients_sha256
    ):
        raise ValueError("matched residuals and control state identities differ")
    if response_metadata.source_residuals_sha256 != matched_metadata.residuals_sha256:
        raise ValueError("response programs and matched residual identities differ")
    if (
        coordinate_metadata.source_cellwise_residuals_sha256
        != matched_metadata.cellwise_residuals_sha256
    ):
        raise ValueError("response coordinates and cellwise residual identities differ")
    if (
        coordinate_metadata.source_response_programs_sha256
        != response_metadata.programs_sha256
    ):
        raise ValueError("response coordinates and response-program identities differ")
    if block_metadata.source_programs_sha256 != response_metadata.programs_sha256:
        raise ValueError("response blocks and response-program identities differ")
    if (
        block_metadata.source_coefficients_sha256
        != response_metadata.coefficients_sha256
    ):
        raise ValueError("response blocks and response-coefficient identities differ")
    if block_metadata.response_gene_ids_sha256 != response_gene_ids_sha256:
        raise ValueError("response blocks and response-panel gene axes differ")
    return block_metadata


def _profile(
    stage_id: str,
    path: Path,
    *,
    method_path: tuple[str, ...],
    device_path: tuple[str, ...],
    precision_path: tuple[str, ...],
) -> ExecutionProfileIdentity:
    """Extract one named execution profile from validated stage metadata."""
    payload: object = _read_json(path)

    def resolve(keys: tuple[str, ...]) -> object:
        value = payload
        for key in keys:
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"{stage_id} metadata lacks {'.'.join(keys)}")
            value = value[key]
        return value

    return ExecutionProfileIdentity(
        stage_id=stage_id,
        metadata_sha256=sha256_file(path),
        method=str(resolve(method_path)),
        device=str(resolve(device_path)),
        precision=str(resolve(precision_path)),
    )


def _split_rows(
    values: np.ndarray,
    labels: np.ndarray,
    split_labels: np.ndarray,
    splits: PerturbationSplitOrder,
) -> tuple[np.ndarray, np.ndarray]:
    """Reorder fit and tune rows against the canonical split declaration."""
    expected = {"fit": splits.fit, "tune": splits.tune}
    results: dict[str, np.ndarray] = {}
    for split, perturbations in expected.items():
        observed = labels[split_labels == split]
        if tuple(observed.tolist()) != perturbations:
            raise ValueError(f"matched {split} perturbation order changed")
        results[split] = np.asarray(values[split_labels == split], dtype=np.float32)
    return results["fit"], results["tune"]


def _load_matched_targets(
    residuals_path: Path,
    metadata_path: Path,
    splits: PerturbationSplitOrder,
) -> _MatchedTargets:
    """Load and validate the ordered fit/tune ctrl19-matched response targets."""
    metadata = MatchedControlResidualMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )
    with np.load(residuals_path, allow_pickle=False) as archive:
        _require_archive_schema(
            archive,
            {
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
            },
            label="matched-control residuals",
        )
        labels = np.asarray(archive["perturbation_labels"]).astype(str)
        split_labels = np.asarray(archive["split_labels"]).astype(str)
        values = np.asarray(archive["residuals"], dtype=np.float32, order="C")
        matched_control_means = np.asarray(
            archive["matched_control_means"], dtype=np.float32, order="C"
        )
        gene_ids = tuple(np.asarray(archive["response_gene_ids"]).astype(str).tolist())
        for name, digest in (
            ("treated_means", metadata.treated_means_sha256),
            ("matched_control_means", metadata.matched_control_means_sha256),
            ("residuals", metadata.residuals_sha256),
        ):
            _require_array_digest(
                archive,
                name,
                digest,
                label="matched-control residuals",
            )
        for name, digest in (
            ("perturbation_labels", metadata.perturbation_labels_sha256),
            ("split_labels", metadata.split_labels_sha256),
            ("response_gene_ids", metadata.response_gene_ids_sha256),
            ("residual_cell_ids", metadata.residual_cell_ids_sha256),
            (
                "residual_cell_perturbation_labels",
                metadata.residual_cell_perturbation_labels_sha256,
            ),
            (
                "residual_cell_split_labels",
                metadata.residual_cell_split_labels_sha256,
            ),
        ):
            _require_string_axis_digest(
                archive,
                name,
                digest,
                label="matched-control residuals",
            )
    if ordered_strings_sha256(gene_ids) != metadata.response_gene_ids_sha256:
        raise ValueError("matched-control response gene order changed")
    fit, tune = _split_rows(values, labels, split_labels, splits)
    control_fit, control_tune = _split_rows(
        matched_control_means,
        labels,
        split_labels,
        splits,
    )
    return _MatchedTargets(
        fit=fit,
        tune=tune,
        control_fit=control_fit,
        control_tune=control_tune,
        metadata=metadata,
    )


def _project_matched_control_coefficients(
    matched: _MatchedTargets,
    decoder: np.ndarray,
    *,
    ridge: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project matched-control means into the historical response coordinates."""
    basis = np.asarray(decoder, dtype=np.float32)
    centered = np.asarray(
        basis - basis.mean(axis=0, keepdims=True),
        dtype=np.float32,
    )
    gram = centered.T @ centered
    penalty = np.eye(int(gram.shape[0]), dtype=np.float32) * float(ridge)
    projector = np.linalg.solve(gram + penalty, centered.T).astype(np.float32)
    return (
        np.asarray(matched.control_fit @ projector.T, dtype=np.float32),
        np.asarray(matched.control_tune @ projector.T, dtype=np.float32),
    )


def _mean_rows_by_perturbation(
    values: np.ndarray,
    labels: np.ndarray,
    ordered_labels: tuple[str, ...],
) -> np.ndarray:
    """Average rows for each perturbation in one declared order."""
    means: list[np.ndarray] = []
    for label in ordered_labels:
        selected = values[labels == label]
        if selected.shape[0] == 0:
            raise ValueError(f"coordinate archive lacks perturbation {label!r}")
        means.append(np.asarray(selected.mean(axis=0), dtype=np.float32))
    return np.stack(means, axis=0)


def _load_coordinate_targets(
    coordinates_path: Path,
    metadata_path: Path,
    splits: PerturbationSplitOrder,
) -> _CoordinateTargets:
    """Reduce cell coordinates to ordered perturbation coefficient targets."""
    metadata = ResponseCoordinateMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )
    with np.load(coordinates_path, allow_pickle=False) as archive:
        _require_archive_schema(
            archive,
            {
                "decoder",
                "coefficients",
                "eigenvalues",
                "reconstruction_rmse",
                "cell_ids",
                "perturbation_labels",
                "split_labels",
                "response_gene_ids",
            },
            label="response coordinates",
        )
        for name, digest in (
            ("decoder", metadata.decoder_sha256),
            ("coefficients", metadata.coefficients_sha256),
            ("eigenvalues", metadata.eigenvalues_sha256),
            ("reconstruction_rmse", metadata.reconstruction_rmse_sha256),
        ):
            _require_array_digest(
                archive,
                name,
                digest,
                label="response coordinates",
            )
        for name, digest in (
            ("cell_ids", metadata.cell_ids_sha256),
            (
                "perturbation_labels",
                metadata.perturbation_labels_sha256,
            ),
            ("split_labels", metadata.split_labels_sha256),
            ("response_gene_ids", metadata.response_gene_ids_sha256),
        ):
            _require_string_axis_digest(
                archive,
                name,
                digest,
                label="response coordinates",
            )
        coefficients = np.asarray(archive["coefficients"], dtype=np.float32, order="C")
        decoder = np.asarray(archive["decoder"], dtype=np.float32, order="C")
        labels = np.asarray(archive["perturbation_labels"]).astype(str)
        split_labels = np.asarray(archive["split_labels"]).astype(str)
    if set(split_labels.tolist()) != {"fit", "tune"}:
        raise ValueError("response-coordinate targets contain a non-training split")
    return _CoordinateTargets(
        fit=_mean_rows_by_perturbation(
            coefficients[split_labels == "fit"],
            labels[split_labels == "fit"],
            splits.fit,
        ),
        tune=_mean_rows_by_perturbation(
            coefficients[split_labels == "tune"],
            labels[split_labels == "tune"],
            splits.tune,
        ),
        decoder=decoder,
        block_decoder=decoder,
        metadata=metadata,
    )


def _build_global_truth(
    atlas_path: Path,
    response_gene_ids: tuple[str, ...],
    splits: PerturbationSplitOrder,
    config: ResponseTargetBundleConfig,
    *,
    device: str,
) -> _GlobalTruth:
    """Build the sole PearsonDelta truth surface against canonical controls."""
    metadata = read_slim_atlas_metadata(atlas_path)
    if metadata.expression_surface != "log1p_cp10k":
        raise ValueError("response scoring requires log1p_cp10k expression")

    ordered = (config.control_label,) + splits.fit + splits.tune + splits.hold
    label_index = {label: index for index, label in enumerate(ordered)}
    with FastH5ADLoader(atlas_path) as atlas:
        if atlas.n_obs != metadata.selected_cell_count:
            raise ValueError("canonical cell axis differs from slim-atlas metadata")
        labels = atlas.read_obs_column("gene").astype(str)
        selected_rows = np.flatnonzero(np.isin(labels, np.asarray(ordered, dtype=str)))
        surface = atlas.read_selected(
            row_idx=selected_rows,
            gene_ids=response_gene_ids,
        )
        if surface.missing_gene_ids:
            raise ValueError(
                f"slim atlas lacks response genes: {surface.missing_gene_ids[:8]}"
            )
        encoded = np.fromiter(
            (label_index[str(label)] for label in labels[selected_rows]),
            dtype=np.int64,
            count=selected_rows.size,
        )
        order = np.argsort(encoded, kind="stable")
        sorted_groups = encoded[order]
        counts = np.bincount(sorted_groups, minlength=len(ordered))
        values = torch.as_tensor(
            np.asarray(surface.values[order], dtype=np.float32, order="C"),
            device=torch.device(device),
        ).to(torch.float64)
        lengths = torch.as_tensor(counts, dtype=torch.long, device=values.device)
        sums_tensor = torch.segment_reduce(values, reduce="sum", lengths=lengths)
        means = (sums_tensor / lengths.to(torch.float64).unsqueeze(1)).to(torch.float32)
        cell_ids_sha256 = ordered_strings_sha256(tuple(atlas.obs_names.astype(str)))

    if np.any(counts == 0):
        missing = tuple(ordered[index] for index in np.flatnonzero(counts == 0))
        raise ValueError(f"slim atlas lacks scoring populations: {missing[:8]}")
    means = means.cpu().numpy().astype(np.float32, copy=False)
    global_control = means[0]
    deltas = np.asarray(means[1:] - global_control, dtype=np.float32)
    fit_stop = len(splits.fit)
    tune_stop = fit_stop + len(splits.tune)
    return _GlobalTruth(
        fit=deltas[:fit_stop],
        tune=deltas[fit_stop:tune_stop],
        hold=deltas[tune_stop:],
        fit_counts=counts[1 : 1 + fit_stop],
        tune_counts=counts[1 + fit_stop : 1 + tune_stop],
        hold_counts=counts[1 + tune_stop :],
        cell_count=metadata.selected_cell_count,
        cell_ids_sha256=cell_ids_sha256,
    )


def _read_descriptors(
    path: Path,
    metadata: Ctrl19HoldoutMetadata,
    splits: PerturbationSplitOrder,
) -> _Descriptors:
    """Read and authenticate the S6 ctrl19 archive against its metadata."""
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "ctrl19_fit",
            "ctrl19_tune",
            "ctrl19_hold",
            "perts_fit",
            "perts_tune",
            "perts_hold",
        }
        observed_keys = set(archive.files)
        if not required.issubset(observed_keys):
            raise ValueError("ctrl19 holdout archive lacks required arrays")
        if observed_keys != set(metadata.array_sha256):
            raise ValueError("ctrl19 holdout archive differs from its metadata schema")
        for name, expected_sha256 in metadata.array_sha256.items():
            if typed_array_sha256(np.asarray(archive[name])) != expected_sha256:
                raise ValueError(f"ctrl19 holdout array bytes changed: {name}")
        observed = {
            split: tuple(np.asarray(archive[f"perts_{split}"]).astype(str).tolist())
            for split in ("fit", "tune", "hold")
        }
        if observed != {"fit": splits.fit, "tune": splits.tune, "hold": splits.hold}:
            raise ValueError("ctrl19 perturbation order changed")
        values = _Descriptors(
            fit=np.asarray(archive["ctrl19_fit"], dtype=np.float32, order="C"),
            tune=np.asarray(archive["ctrl19_tune"], dtype=np.float32, order="C"),
            hold=np.asarray(archive["ctrl19_hold"], dtype=np.float32, order="C"),
            metadata=metadata,
        )
    return values


def _validate_descriptor_dimensions(
    values: _Descriptors,
    splits: PerturbationSplitOrder,
) -> None:
    """Validate ctrl19 split dimensions, metadata counts, and finite values."""
    if (
        values.fit.shape[1] != values.tune.shape[1]
        or values.fit.shape[1] != values.hold.shape[1]
    ):
        raise ValueError("ctrl19 widths differ across splits")
    if values.fit.shape[0] != len(splits.fit):
        raise ValueError("ctrl19 fit rows differ from split order")
    if values.tune.shape[0] != len(splits.tune):
        raise ValueError("ctrl19 tune rows differ from split order")
    if values.hold.shape[0] != len(splits.hold):
        raise ValueError("ctrl19 hold rows differ from split order")
    if values.fit.shape[1] != values.metadata.control_dimensions:
        raise ValueError("ctrl19 width differs from its metadata")
    if (
        values.metadata.fit_rows != len(splits.fit)
        or values.metadata.tune_rows != len(splits.tune)
        or values.metadata.hold_rows != len(splits.hold)
    ):
        raise ValueError("ctrl19 row counts differ from its metadata")
    if not all(
        np.isfinite(value).all() for value in (values.fit, values.tune, values.hold)
    ):
        raise ValueError("ctrl19 rows must be finite")


def _load_descriptors(
    path: Path,
    metadata_path: Path,
    splits: PerturbationSplitOrder,
) -> _Descriptors:
    """Load S6 ctrl19 rows whose hold values use no hold response."""
    metadata = Ctrl19HoldoutMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )
    values = _read_descriptors(path, metadata, splits)
    _validate_descriptor_dimensions(values, splits)
    return values


def _row_correlation_mean(left: np.ndarray, right: np.ndarray) -> float:
    """Return the mean rowwise Pearson correlation for two response matrices."""
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"row-correlation shapes differ: {x.shape} != {y.shape}")
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    denominator = np.maximum(
        np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1),
        1.0e-12,
    )
    return float(np.mean(np.sum(x * y, axis=1) / denominator))


def _ridge_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    predict_x: np.ndarray,
    penalty: float,
) -> np.ndarray:
    """Fit a ridge map with an unregularized intercept and predict response rows."""
    x = np.asarray(train_x, dtype=np.float64)
    y = np.asarray(train_y, dtype=np.float64)
    prediction = np.asarray(predict_x, dtype=np.float64)
    x_augmented = np.concatenate(
        (x, np.ones((x.shape[0], 1), dtype=np.float64)), axis=1
    )
    prediction_augmented = np.concatenate(
        (prediction, np.ones((prediction.shape[0], 1), dtype=np.float64)), axis=1
    )
    regularizer = np.eye(x_augmented.shape[1], dtype=np.float64) * penalty
    regularizer[-1, -1] = 0.0
    coefficients = np.linalg.solve(
        x_augmented.T @ x_augmented + regularizer,
        x_augmented.T @ y,
    )
    return np.asarray(prediction_augmented @ coefficients, dtype=np.float32)


def _predict_hold_shift(
    descriptors: _Descriptors,
    fit_shift: np.ndarray,
    tune_shift: np.ndarray,
    config: ResponseTargetBundleConfig,
) -> tuple[np.ndarray, HoldShiftRidgeDiagnostics]:
    """Select on tune rows, refit on fit+tune, and predict hold without hold truth."""
    candidates: list[RidgeCandidate] = []
    best_penalty = config.ridge_penalties[0]
    best_score = -1.0
    for penalty in config.ridge_penalties:
        if not np.isfinite(penalty) or penalty <= 0.0:
            raise ValueError("hold-shift ridge penalties must be positive")
        tune_prediction = _ridge_predict(
            descriptors.fit,
            fit_shift,
            descriptors.tune,
            penalty,
        )
        score = _row_correlation_mean(tune_prediction, tune_shift)
        candidates.append(RidgeCandidate(penalty=penalty, tune_row_correlation=score))
        if score > best_score:
            best_score = score
            best_penalty = penalty

    if config.refit_scope == "fit_only":
        refit_x = descriptors.fit
        refit_y = fit_shift
    else:
        refit_x = np.concatenate((descriptors.fit, descriptors.tune), axis=0)
        refit_y = np.concatenate((fit_shift, tune_shift), axis=0)
    hold = _ridge_predict(
        refit_x,
        refit_y,
        descriptors.hold,
        best_penalty,
    )
    return hold, HoldShiftRidgeDiagnostics(
        refit_scope=config.refit_scope,
        fit_response_rows=fit_shift.shape[0],
        tune_response_rows=tune_shift.shape[0],
        control_state_component_count=descriptors.fit.shape[1],
        selected_penalty=best_penalty,
        selected_tune_row_correlation=best_score,
        candidates=tuple(candidates),
    )


def _array_digests(arrays: dict[str, np.ndarray]) -> dict[str, str]:
    """Digest every named array with its dtype and shape."""
    return {name: typed_array_sha256(value) for name, value in arrays.items()}


def _bundle_id(
    training_digests: dict[str, str],
    scoring_digests: dict[str, str],
    sources: tuple[SourceArtifactIdentity, ...],
) -> str:
    """Derive one identity from every model array, score array, and source file."""
    payload = {
        "training": training_digests,
        "scoring": scoring_digests,
        "sources": [source.model_dump(mode="json") for source in sources],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(encoded)


def build_response_target_base(
    *,
    slim_atlas: Path,
    control_program_panel: Path,
    response_program_panel: Path,
    control_program_bank: Path,
    control_program_bank_metadata: Path,
    control_state: Path,
    control_state_metadata: Path,
    matched_control_residuals: Path,
    matched_control_residuals_metadata: Path,
    response_program_bank: Path,
    response_program_bank_metadata: Path,
    response_coordinates: Path,
    response_coordinates_metadata: Path,
    response_block_definitions: Path,
    response_block_definitions_metadata: Path,
    perturbation_splits: Path,
    config: ResponseTargetBundleConfig,
    device: str = "cpu",
) -> ResponseTargetBase:
    """Freeze preliminary fit/tune targets and isolated PearsonDelta truth."""
    splits = read_perturbation_split_order(perturbation_splits)
    control_panel = ControlProgramPanel.model_validate_json(
        control_program_panel.read_text(encoding="utf-8")
    )
    response_panel = ResponseProgramPanel.model_validate_json(
        response_program_panel.read_text(encoding="utf-8")
    )
    response_gene_ids = tuple(gene.ensembl_gene_id for gene in response_panel.genes)

    control_metadata = ControlProgramBankMetadata.model_validate_json(
        control_program_bank_metadata.read_text(encoding="utf-8")
    )
    state_metadata = ControlStateMetadata.model_validate_json(
        control_state_metadata.read_text(encoding="utf-8")
    )
    response_metadata = ResponseProgramBankMetadata.model_validate_json(
        response_program_bank_metadata.read_text(encoding="utf-8")
    )
    matched = _load_matched_targets(
        matched_control_residuals,
        matched_control_residuals_metadata,
        splits,
    )
    coordinates = _load_coordinate_targets(
        response_coordinates,
        response_coordinates_metadata,
        splits,
    )
    if matched.metadata.response_gene_ids_sha256 != response_panel.gene_ids_sha256:
        raise ValueError("matched targets and response panel use different gene axes")
    if response_metadata.response_gene_ids_sha256 != response_panel.gene_ids_sha256:
        raise ValueError("response programs and response panel use different gene axes")
    if coordinates.metadata.response_gene_ids_sha256 != response_panel.gene_ids_sha256:
        raise ValueError(
            "response coordinates and response panel use different gene axes"
        )
    split_digests = {
        "fit": ordered_strings_sha256(splits.fit),
        "tune": ordered_strings_sha256(splits.tune),
        "hold": ordered_strings_sha256(splits.hold),
    }
    if (
        state_metadata.fit_perturbations_sha256 != split_digests["fit"]
        or state_metadata.tune_perturbations_sha256 != split_digests["tune"]
        or state_metadata.hold_perturbations_sha256 != split_digests["hold"]
    ):
        raise ValueError("control state and canonical perturbation splits differ")
    if (
        matched.metadata.fit_perturbation_count != len(splits.fit)
        or matched.metadata.tune_perturbation_count != len(splits.tune)
        or response_metadata.fit_perturbation_count != len(splits.fit)
        or response_metadata.tune_perturbation_count != len(splits.tune)
    ):
        raise ValueError("fit/tune producer counts differ from canonical splits")
    if control_metadata.realized_rank != state_metadata.component_count:
        raise ValueError(
            "control-program bank and projected control-state widths differ"
        )
    block_metadata = _validate_bound_sources(
        control_program_bank=control_program_bank,
        control_metadata=control_metadata,
        control_state=control_state,
        state_metadata=state_metadata,
        response_program_bank=response_program_bank,
        response_metadata=response_metadata,
        response_block_definitions=response_block_definitions,
        response_block_definitions_metadata=response_block_definitions_metadata,
        matched_metadata=matched.metadata,
        coordinate_metadata=coordinates.metadata,
        response_gene_ids_sha256=response_panel.gene_ids_sha256,
    )
    if block_metadata.component_count != coordinates.metadata.component_count:
        raise ValueError("response blocks and response-coordinate dimensions differ")

    control_coefficients_fit, control_coefficients_tune = (
        _project_matched_control_coefficients(
            matched,
            coordinates.block_decoder,
            ridge=1.0e-3,
        )
    )

    truth = _build_global_truth(
        slim_atlas,
        response_gene_ids,
        splits,
        config,
        device=device,
    )
    fit_shift = np.asarray(truth.fit - matched.fit, dtype=np.float32)
    tune_shift = np.asarray(truth.tune - matched.tune, dtype=np.float32)
    fit_error = float(np.max(np.abs(matched.fit + fit_shift - truth.fit)))
    tune_error = float(np.max(np.abs(matched.tune + tune_shift - truth.tune)))
    if max(fit_error, tune_error) > config.identity_tolerance:
        raise ValueError("matched target plus gene shift differs from global truth")

    training_arrays = {
        "response_gene_ids": np.asarray(response_gene_ids, dtype=str),
        "perts_fit": np.asarray(splits.fit, dtype=str),
        "perts_tune": np.asarray(splits.tune, dtype=str),
        "perts_hold": np.asarray(splits.hold, dtype=str),
        "matched_delta_fit": matched.fit,
        "matched_delta_tune": matched.tune,
        "gene_shift_fit": fit_shift,
        "gene_shift_tune": tune_shift,
        "coefficient_targets_fit": coordinates.fit,
        "coefficient_targets_tune": coordinates.tune,
        "control_coefficients_fit": control_coefficients_fit,
        "control_coefficients_tune": control_coefficients_tune,
        "response_decoder": coordinates.decoder,
    }
    scoring_arrays = {
        "response_gene_ids": np.asarray(response_gene_ids, dtype=str),
        "perts_fit": np.asarray(splits.fit, dtype=str),
        "perts_tune": np.asarray(splits.tune, dtype=str),
        "perts_hold": np.asarray(splits.hold, dtype=str),
        "global_delta_fit": truth.fit,
        "global_delta_tune": truth.tune,
        "global_delta_hold": truth.hold,
        "counts_fit": truth.fit_counts,
        "counts_tune": truth.tune_counts,
        "counts_hold": truth.hold_counts,
    }
    training_digests = _array_digests(training_arrays)
    scoring_digests = _array_digests(scoring_arrays)

    input_paths = {
        "slim_atlas": slim_atlas,
        "control_program_panel": control_program_panel,
        "response_program_panel": response_program_panel,
        "control_program_bank": control_program_bank,
        "control_program_bank_metadata": control_program_bank_metadata,
        "control_state": control_state,
        "control_state_metadata": control_state_metadata,
        "matched_control_residuals": matched_control_residuals,
        "matched_control_residuals_metadata": matched_control_residuals_metadata,
        "response_program_bank": response_program_bank,
        "response_program_bank_metadata": response_program_bank_metadata,
        "response_coordinates": response_coordinates,
        "response_coordinates_metadata": response_coordinates_metadata,
        "response_block_definitions": response_block_definitions,
        "response_block_definitions_metadata": response_block_definitions_metadata,
        "perturbation_splits": perturbation_splits,
    }
    sources = tuple(_source_identity(name, path) for name, path in input_paths.items())
    profiles = (
        ExecutionProfileIdentity(
            stage_id="build_control_program_bank",
            metadata_sha256=sha256_file(control_program_bank_metadata),
            method=control_metadata.method,
            device=control_metadata.factorization_backend,
            precision="float32",
        ),
        _profile(
            "build_control_state_projection",
            control_state_metadata,
            method_path=("solver", "method"),
            device_path=("solver", "device"),
            precision_path=("solver", "precision"),
        ),
        _profile(
            "build_matched_control_residuals",
            matched_control_residuals_metadata,
            method_path=("transport", "method"),
            device_path=("transport", "device"),
            precision_path=("transport", "precision"),
        ),
        _profile(
            "build_response_program_bank",
            response_program_bank_metadata,
            method_path=("solver", "method"),
            device_path=("solver", "device"),
            precision_path=("solver", "precision"),
        ),
        _profile(
            "build_response_coordinates",
            response_coordinates_metadata,
            method_path=("diagnostics", "method"),
            device_path=("diagnostics", "device"),
            precision_path=("diagnostics", "precision"),
        ),
        ExecutionProfileIdentity(
            stage_id="build_response_block_definitions",
            metadata_sha256=sha256_file(response_block_definitions_metadata),
            method=block_metadata.parity_profile,
            device=block_metadata.parameters.rotation_device,
            precision=block_metadata.parameters.rotation_precision,
        ),
    )
    metadata = ResponseTargetBaseMetadata(
        base_id=_bundle_id(training_digests, scoring_digests, sources),
        fit_perturbation_count=len(splits.fit),
        tune_perturbation_count=len(splits.tune),
        hold_perturbation_count=len(splits.hold),
        canonical_cell_count=truth.cell_count,
        control_gene_count=control_panel.selected_gene_count,
        response_gene_count=response_panel.source_gene_count,
        coordinate_count=coordinates.metadata.component_count,
        canonical_cell_ids_sha256=truth.cell_ids_sha256,
        control_gene_ids_sha256=control_panel.selected_gene_ids_sha256,
        response_gene_ids_sha256=response_panel.gene_ids_sha256,
        fit_perturbations_sha256=split_digests["fit"],
        tune_perturbations_sha256=split_digests["tune"],
        hold_perturbations_sha256=split_digests["hold"],
        training_array_sha256=training_digests,
        scoring_array_sha256=scoring_digests,
        source_artifacts=sources,
        execution_profiles=profiles,
        fit_target_identity_maximum_absolute_error=fit_error,
        tune_target_identity_maximum_absolute_error=tune_error,
    )
    return ResponseTargetBase(
        training_arrays=training_arrays,
        scoring_arrays=scoring_arrays,
        metadata=metadata,
    )


def write_response_target_base(
    training_destination: Path,
    scoring_destination: Path,
    metadata_destination: Path,
    bundle: ResponseTargetBase,
) -> None:
    """Write preliminary training, isolated scoring, and identity artifacts."""
    write_deterministic_npz(training_destination, **bundle.training_arrays)
    write_deterministic_npz(scoring_destination, **bundle.scoring_arrays)
    write_bytes_atomic(metadata_destination, model_json_bytes(bundle.metadata))


def build_response_target_bundle(
    *,
    response_target_base: Path,
    response_target_base_metadata: Path,
    ctrl19_holdout: Path,
    ctrl19_holdout_metadata: Path,
    config: ResponseTargetBundleConfig,
) -> ResponseTargetBundle:
    """Add the S6 legal hold shift to the preliminary R5 target base."""
    base_metadata = ResponseTargetBaseMetadata.model_validate_json(
        response_target_base_metadata.read_text(encoding="utf-8")
    )
    expected_keys = {
        "response_gene_ids",
        "perts_fit",
        "perts_tune",
        "perts_hold",
        "matched_delta_fit",
        "matched_delta_tune",
        "gene_shift_fit",
        "gene_shift_tune",
        "coefficient_targets_fit",
        "coefficient_targets_tune",
        "control_coefficients_fit",
        "control_coefficients_tune",
        "response_decoder",
    }
    with np.load(response_target_base, allow_pickle=False) as archive:
        if set(archive.files) != expected_keys:
            raise ValueError("response-target base has an unexpected schema")
        training_arrays = {
            name: np.asarray(archive[name]).copy() for name in archive.files
        }
    observed_digests = _array_digests(training_arrays)
    if observed_digests != base_metadata.training_array_sha256:
        raise ValueError("response-target base arrays differ from metadata")
    for axis, field_digest in (
        ("response_gene_ids", base_metadata.response_gene_ids_sha256),
        ("perts_fit", base_metadata.fit_perturbations_sha256),
        ("perts_tune", base_metadata.tune_perturbations_sha256),
        ("perts_hold", base_metadata.hold_perturbations_sha256),
    ):
        values = tuple(training_arrays[axis].astype(str).tolist())
        if ordered_strings_sha256(values) != field_digest:
            raise ValueError(f"response-target base {axis} order differs from metadata")
    expected_base_id = _bundle_id(
        observed_digests,
        base_metadata.scoring_array_sha256,
        base_metadata.source_artifacts,
    )
    if expected_base_id != base_metadata.base_id:
        raise ValueError("response-target base identity differs from metadata")

    splits = PerturbationSplitOrder(
        fit=tuple(training_arrays["perts_fit"].astype(str).tolist()),
        tune=tuple(training_arrays["perts_tune"].astype(str).tolist()),
        hold=tuple(training_arrays["perts_hold"].astype(str).tolist()),
    )
    descriptors = _load_descriptors(
        ctrl19_holdout,
        ctrl19_holdout_metadata,
        splits,
    )
    hold_shift, ridge = _predict_hold_shift(
        descriptors,
        np.asarray(training_arrays["gene_shift_fit"], dtype=np.float32),
        np.asarray(training_arrays["gene_shift_tune"], dtype=np.float32),
        config,
    )
    training_arrays["gene_shift_hold"] = hold_shift
    training_digests = _array_digests(training_arrays)
    sources = (
        _source_identity("response_target_base", response_target_base),
        _source_identity(
            "response_target_base_metadata", response_target_base_metadata
        ),
        _source_identity("ctrl19_holdout", ctrl19_holdout),
        _source_identity("ctrl19_holdout_metadata", ctrl19_holdout_metadata),
    )
    metadata = ResponseTargetBundleMetadata(
        bundle_id=_bundle_id(
            training_digests,
            base_metadata.scoring_array_sha256,
            sources,
        ),
        base_id=base_metadata.base_id,
        base_metadata=base_metadata,
        training_array_sha256=training_digests,
        source_artifacts=sources,
        ctrl19_holdout=descriptors.metadata,
        hold_shift_ridge=ridge,
    )
    return ResponseTargetBundle(
        training_arrays=training_arrays,
        metadata=metadata,
    )


def write_response_target_bundle(
    training_destination: Path,
    metadata_destination: Path,
    bundle: ResponseTargetBundle,
) -> None:
    """Write the final hold-enriched training artifact and shared identity."""
    write_deterministic_npz(training_destination, **bundle.training_arrays)
    write_bytes_atomic(metadata_destination, model_json_bytes(bundle.metadata))
