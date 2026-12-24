"""Build the K562 control-expression residuals and cNMF program bank."""

from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.cluster import kmeans_plusplus

from rico.config import ControlProgramBankConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.atlas import (
    SlimAtlasMetadata,
    read_slim_atlas_metadata,
)
from rico.domain.gene_panels import (
    ControlProgramPanel,
)
from rico.files import (
    BinaryInput,
    FileSource,
    atomic_output,
    open_binary,
    write_bytes_atomic,
)
from rico.hashing import ordered_strings_sha256, typed_array_sha256
from rico.serialization import model_json_bytes
from rico.solvers.exact_kmeans import certify_kmeans, exact_kmeans

CONTROL_RESIDUAL_COVARIATES = ("mitopercent", "IEG_score")
CANONICAL_EXPRESSION_SURFACE = "log1p_cp10k"
CANONICAL_TARGET_SUM = 10_000.0
DEFAULT_DETERMINISTIC_CUBLAS_WORKSPACE = ":16:8"
DETERMINISTIC_CUBLAS_WORKSPACES = frozenset({":16:8", ":4096:8"})
MANTRA_REPOSITORY = "https://github.com/pvd232/MANTRA.git"
_CUDA_INITIALIZED_AT_MODULE_IMPORT = torch.cuda.is_initialized()
_CUBLAS_WORKSPACE_AT_MODULE_IMPORT = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
if not _CUDA_INITIALIZED_AT_MODULE_IMPORT:
    os.environ.setdefault(
        "CUBLAS_WORKSPACE_CONFIG",
        DEFAULT_DETERMINISTIC_CUBLAS_WORKSPACE,
    )


class ControlProgramRecord(BaseModel):
    """Make persisted control-program records immutable and reject unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ControlProgramProducerEvidence(ControlProgramRecord):
    """Identify the source file and functions that define a control-program operation."""

    repository: str = Field(description="Remote repository containing the producer.")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    path: str = Field(description="Repository-relative producer source path.")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    functions: tuple[str, ...] = Field(min_length=1)


class ControlProgramRecipe(ControlProgramRecord):
    """Bind residualization, NMF, and consensus to reviewed producer identities."""

    residualization: ControlProgramProducerEvidence
    factorization: ControlProgramProducerEvidence
    consensus: ControlProgramProducerEvidence


class ControlResidualsMetadata(ControlProgramRecord):
    """Bind one residual matrix to its fitted cells, genes, and covariates."""

    method: str = Field(description="Named expression residualization procedure.")
    control_label: str = Field(description="Label that selected fitted control cells.")
    control_cell_count: int = Field(gt=0, description="Fitted control-cell count.")
    control_gene_count: int = Field(gt=0, description="Fitted control-gene count.")
    control_cell_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of fitted control-cell identifiers in atlas order.",
    )
    control_gene_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of fitted control-gene identifiers in cNMF order.",
    )
    gene_ordering: str = Field(
        description="Rule that orders panel genes before residualization and cNMF."
    )
    covariates: tuple[str, ...] = Field(
        min_length=1,
        description="Ordered covariates regressed from control expression.",
    )
    immediate_early_genes_present: tuple[str, ...] = Field(
        description="Declared IEG symbols found and averaged in the slim atlas."
    )
    immediate_early_genes_missing: tuple[str, ...] = Field(
        description="Declared IEG symbols absent from the slim-atlas gene axis."
    )
    covariate_regression_includes_intercept: bool = Field(
        description="Whether the fitted covariate design includes an intercept column."
    )
    expression_shift_nonnegative: bool = Field(
        description="Whether each residual gene is shifted to a non-negative minimum."
    )
    residuals_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the adjusted and shifted control-expression matrix.",
    )
    regression_coefficients_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of fitted covariate and intercept coefficients.",
    )
    gene_shifts_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of per-gene shifts applied after residualization.",
    )

    @model_validator(mode="after")
    def validate_method(self) -> ControlResidualsMetadata:
        """Require the selected two-covariate, intercept-bearing residualization."""
        if self.covariates != CONTROL_RESIDUAL_COVARIATES:
            raise ValueError("control residuals require mitopercent and IEG_score")
        if not self.covariate_regression_includes_intercept:
            raise ValueError("control residualization must include an intercept")
        if not self.expression_shift_nonnegative:
            raise ValueError("control residuals must be shifted non-negative")
        if self.gene_ordering != "lexicographic Ensembl gene identifier":
            raise ValueError("control residual gene ordering is not the accepted rule")
        present = set(self.immediate_early_genes_present)
        missing = set(self.immediate_early_genes_missing)
        if present.intersection(missing):
            raise ValueError("an immediate-early gene cannot be present and missing")
        return self


class ControlProgramBankMetadata(ControlProgramRecord):
    """Bind one stable cNMF bank to its algorithm, axes, and realized rank."""

    method: str = Field(description="Named factorization and consensus procedure.")
    producer_recipe: ControlProgramRecipe = Field(
        description="Source revisions for residualization, factorization and clustering."
    )
    control_cell_count: int = Field(
        gt=0,
        description="Control cells supplied to every parallel NMF restart.",
    )
    control_gene_count: int = Field(
        gt=0,
        description="Control-panel genes represented by each program column.",
    )
    nominal_rank: int = Field(
        gt=0,
        description="Programs fitted independently in each NMF restart.",
    )
    realized_rank: int = Field(
        gt=0,
        description="Consensus programs retained after run-coverage filtering.",
    )
    restarts: int = Field(
        gt=1,
        description="Parallel NMF initializations contributing candidate programs.",
    )
    max_iterations: int = Field(
        gt=0,
        description="Maximum multiplicative-update iterations allowed.",
    )
    completed_iterations: int = Field(
        gt=0,
        description="Multiplicative-update iterations executed before termination.",
    )
    random_seed: int = Field(
        ge=0,
        description="Shared NMF initialization and consensus KMeans seed.",
    )
    program_regularization: float = Field(
        ge=0.0,
        description="Regularization applied to NMF program loadings.",
    )
    usage_regularization: float = Field(
        ge=0.0,
        description="Regularization applied to cell-specific NMF usages.",
    )
    l1_ratio: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction of each NMF penalty assigned to L1 shrinkage.",
    )
    minimum_run_coverage: float = Field(
        gt=0.0,
        le=1.0,
        description="Minimum restart fraction required to retain a consensus program.",
    )
    factorization_backend: str = Field(
        description="Backend that fitted parallel NMF factors."
    )
    consensus_backend: str = Field(
        description="Backend that clustered normalized candidate programs."
    )
    consensus_initializations: int = Field(
        gt=0,
        description="Independent seeded KMeans starts used for consensus.",
    )
    elapsed_seconds: float = Field(
        gt=0.0,
        description="Wall-clock seconds for factorization and final reconstruction.",
    )
    input_transfer_count: int = Field(
        ge=0,
        description="Host-to-device transfers of the complete residual matrix.",
    )
    input_transfer_bytes: int = Field(
        ge=0,
        description="Residual-matrix bytes transferred from host to the GPU.",
    )
    peak_device_memory_bytes: int = Field(
        ge=0,
        description="Peak allocated GPU memory during factorization and reconstruction.",
    )
    control_cell_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the fitted control-cell axis.",
    )
    control_gene_ids_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the fitted control-gene axis.",
    )
    programs_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the retained gene-by-program consensus matrix.",
    )
    programs_all_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of normalized candidates from every NMF restart.",
    )
    cluster_assignments_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of each candidate program's consensus-cluster assignment.",
    )
    reconstruction_coefficients_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "Digest of control-cell nonnegative coefficients against the final "
            "consensus bank."
        ),
    )
    reconstruction_rmse_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of per-control-cell final consensus reconstruction RMSE.",
    )
    mean_reconstruction_rmse: float = Field(
        ge=0.0,
        description="Mean final consensus reconstruction RMSE across control cells.",
    )
    maximum_reconstruction_rmse: float = Field(
        ge=0.0,
        description="Maximum final consensus reconstruction RMSE across control cells.",
    )
    run_coverage: tuple[float, ...] = Field(
        description="Restart coverage for every nominal consensus cluster."
    )

    @model_validator(mode="after")
    def validate_bank(self) -> ControlProgramBankMetadata:
        """Bind the realized rank to the declared stability-filtering result."""
        if len(self.run_coverage) != self.nominal_rank:
            raise ValueError("run coverage does not match the nominal rank")
        stable_count = sum(
            coverage >= self.minimum_run_coverage for coverage in self.run_coverage
        )
        if stable_count != self.realized_rank:
            raise ValueError("realized rank differs from stable run coverage")
        if self.factorization_backend != "gpu":
            raise ValueError("accepted control-program factorization requires GPU")
        if self.consensus_backend not in {"cpu", "gpu_exact"}:
            raise ValueError("unknown control-program consensus backend")
        if self.input_transfer_count != 1:
            raise ValueError("accepted GPU factorization requires one residual upload")
        if self.input_transfer_bytes <= 0:
            raise ValueError(
                "accepted GPU factorization requires transferred input bytes"
            )
        if self.peak_device_memory_bytes <= 0:
            raise ValueError("accepted GPU factorization requires peak-memory evidence")
        return self


@dataclass(frozen=True)
class ControlResiduals:
    """Carry one validated residualization result between pure functions."""

    residuals: np.ndarray
    cell_ids: np.ndarray
    gene_ids: np.ndarray
    regression_coefficients: np.ndarray
    gene_shifts: np.ndarray
    metadata: ControlResidualsMetadata


@dataclass(frozen=True)
class _ControlResidualSource:
    """Carry the immutable atlas slice consumed by residualization."""

    expression: np.ndarray
    cell_ids: np.ndarray
    gene_ids: tuple[str, ...]
    mito: np.ndarray
    ieg_score: np.ndarray
    present_iegs: tuple[str, ...]
    missing_iegs: tuple[str, ...]
    cell_ids_sha256: str


@dataclass(frozen=True)
class ControlProgramFit:
    """Carry deterministic cNMF arrays before persistence."""

    programs: np.ndarray
    programs_all: np.ndarray
    cluster_assignments: np.ndarray
    run_coverage: np.ndarray
    completed_iterations: int


@dataclass(frozen=True)
class ControlProgramBankFit(ControlProgramFit):
    """Add final-bank coefficients and diagnostics to one cNMF fit."""

    reconstruction_coefficients: np.ndarray
    reconstruction_rmse: np.ndarray
    elapsed_seconds: float
    input_transfer_count: int
    input_transfer_bytes: int
    peak_device_memory_bytes: int


def configure_cuda_determinism(seed: int) -> None:
    """Apply the pinned MANTRA CUDA seed and deterministic backend settings."""
    observed_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if observed_workspace not in DETERMINISTIC_CUBLAS_WORKSPACES:
        raise RuntimeError(
            "CUBLAS_WORKSPACE_CONFIG must select a deterministic cuBLAS workspace "
            "before CUDA initialization"
        )
    if (
        _CUDA_INITIALIZED_AT_MODULE_IMPORT
        and _CUBLAS_WORKSPACE_AT_MODULE_IMPORT not in DETERMINISTIC_CUBLAS_WORKSPACES
    ):
        raise RuntimeError(
            "CUDA was initialized before the deterministic cuBLAS workspace was selected"
        )
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def reviewed_control_program_recipe() -> ControlProgramRecipe:
    """Identify the source of each step used to refit the control programs."""
    return ControlProgramRecipe(
        residualization=ControlProgramProducerEvidence(
            repository=MANTRA_REPOSITORY,
            commit="83af6df07a3958307b33bcd80b93592e80acbe51",
            path="src/mantra/sota/programs/discovery/run_programs_state.py",
            sha256="aca6f052762c5e244a4405b6efbc328618e2eba786212aa6b99af39848428af2",
            functions=("_compute_module_score", "_zscore", "regress_out_covariates"),
        ),
        factorization=ControlProgramProducerEvidence(
            repository=MANTRA_REPOSITORY,
            commit="6bedf04247d76738ff57ff51153166bde9757c10",
            path="SOTA/sota7/src/mantra_sota7/program_discovery/nmf_torch_batched.py",
            sha256="d99feb5ab66dbe59edfa36c1bf1130c1037df5741412d65d01a4b64620b7b35b",
            functions=("nmf_torch_batched",),
        ),
        consensus=ControlProgramProducerEvidence(
            repository="https://github.com/pvd232/bami.git",
            commit="c75e01006ffbee2110b04f7bb823a5e0d60c15e4",
            path="src/bami/diagnostics/exact_kmeans.py",
            sha256="03515249892485aa9ccbbb13db3248d90750ee7e234c88f9fce3a58b0f310047",
            functions=("exact_kmeans", "round_centers", "certify_kmeans"),
        ),
    )


def _control_rows(
    atlas: FastH5ADLoader,
    panel: ControlProgramPanel,
    control_label: str,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return the panel-bound control rows, identifiers, and axis digest."""
    labels = atlas.read_obs_column("gene").astype(str)
    rows = np.flatnonzero(labels == control_label).astype(np.int64)
    if rows.size != panel.fitted_cell_count:
        raise ValueError("slim-atlas control-cell count differs from the control panel")
    cell_ids = atlas.obs_names[rows].astype(str)
    digest = ordered_strings_sha256(tuple(cell_ids.tolist()))
    if digest != panel.fitted_cell_ids_sha256:
        raise ValueError("slim-atlas control-cell order differs from the panel")
    return rows, cell_ids, digest


def _ieg_score(
    atlas: FastH5ADLoader,
    rows: np.ndarray,
    requested_symbols: tuple[str, ...],
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Resolve unique IEG symbols and average their expression per control cell."""
    symbol_to_indices: dict[str, list[int]] = {}
    for index, symbol in enumerate(atlas.read_var_column("gene_name").astype(str)):
        symbol_to_indices.setdefault(symbol, []).append(index)
    duplicated = tuple(
        symbol
        for symbol in requested_symbols
        if len(symbol_to_indices.get(symbol, ())) > 1
    )
    if duplicated:
        raise ValueError(
            f"slim atlas has ambiguous immediate-early-gene symbols: {duplicated}"
        )
    present = tuple(
        symbol
        for symbol in requested_symbols
        if len(symbol_to_indices.get(symbol, ())) == 1
    )
    if not present:
        raise ValueError("slim atlas contains none of the declared IEG symbols")
    missing = tuple(symbol for symbol in requested_symbols if symbol not in present)
    columns = np.asarray(
        [symbol_to_indices[symbol][0] for symbol in present], dtype=np.int64
    )
    score = (
        atlas.read_X_rows_cols(row_idx=rows, col_idx=columns)
        .astype(np.float32)
        .mean(axis=1)
    )
    return score, present, missing


def _load_control_residual_source(
    slim_h5ad: FileSource,
    panel: ControlProgramPanel,
    control_label: str,
) -> _ControlResidualSource:
    """Read and validate the exact atlas slice required for residualization."""
    atlas_metadata = read_slim_atlas_metadata(slim_h5ad)
    with open_binary(slim_h5ad) as stream, FastH5ADLoader(stream) as atlas:
        _validate_slim_atlas(atlas, atlas_metadata)
        missing_obs = {"gene", "mitopercent"}.difference(atlas.obs_keys)
        if missing_obs:
            raise ValueError(
                f"slim atlas lacks required obs fields: {sorted(missing_obs)}"
            )
        if "gene_name" not in atlas.var_keys:
            raise ValueError("slim atlas lacks var['gene_name']")
        rows, cell_ids, cell_digest = _control_rows(atlas, panel, control_label)
        gene_ids = tuple(sorted(panel.selected_gene_ids))
        selected = atlas.read_selected(row_idx=rows, gene_ids=gene_ids)
        if selected.missing_gene_ids:
            raise ValueError(
                f"slim atlas lacks control-panel genes: {selected.missing_gene_ids[:8]}"
            )
        ieg_score, present_iegs, missing_iegs = _ieg_score(
            atlas, rows, panel.immediate_early_genes
        )
        return _ControlResidualSource(
            expression=np.asarray(selected.values, dtype=np.float32, order="C"),
            cell_ids=cell_ids,
            gene_ids=gene_ids,
            mito=atlas.read_obs_column("mitopercent")[rows].astype(np.float32),
            ieg_score=ieg_score,
            present_iegs=present_iegs,
            missing_iegs=missing_iegs,
            cell_ids_sha256=cell_digest,
        )


def _residualize_control_expression(
    expression: np.ndarray, mito: np.ndarray, ieg_score: np.ndarray, device: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regress two covariates and shift every gene to a nonnegative minimum."""
    execution_device = torch.device(device)
    torch_expression = torch.as_tensor(
        expression,
        dtype=torch.float32,
        device=execution_device,
    )
    covariates = torch.stack(
        (
            torch.as_tensor(_zscore(mito), device=execution_device),
            torch.as_tensor(_zscore(ieg_score), device=execution_device),
        ),
        dim=1,
    )
    design = torch.cat(
        (
            covariates,
            torch.ones(
                (covariates.shape[0], 1),
                dtype=torch.float32,
                device=execution_device,
            ),
        ),
        dim=1,
    )
    coefficients = torch.linalg.pinv(design.T @ design).to(torch.float32) @ (
        design.T @ torch_expression
    )
    residuals = torch.nan_to_num(
        torch_expression - design @ coefficients,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    shifts = torch.clamp_min(-residuals.amin(dim=0), 0.0)
    shifted = residuals + shifts
    if not bool(torch.isfinite(shifted).all().item()) or bool(
        (shifted < 0.0).any().item()
    ):
        raise ValueError("control residuals must be finite and non-negative")
    return (
        shifted.detach().cpu().numpy().astype(np.float32, copy=False),
        coefficients.detach().cpu().numpy().astype(np.float32, copy=False),
        shifts.detach().cpu().numpy().astype(np.float32, copy=False),
    )


def build_control_residuals(
    slim_h5ad: FileSource,
    panel: ControlProgramPanel,
    *,
    control_label: str = "non-targeting",
    device: str = "cpu",
) -> ControlResiduals:
    """Residualize selected log1p control expression against mito and IEG scores."""
    if control_label != panel.control_label:
        raise ValueError("configured control label differs from the typed panel")
    source = _load_control_residual_source(slim_h5ad, panel, control_label)
    residuals, coefficients, shifts = _residualize_control_expression(
        source.expression,
        source.mito,
        source.ieg_score,
        device,
    )
    gene_ids = np.asarray(source.gene_ids, dtype=str)
    metadata = ControlResidualsMetadata(
        method="linear_covariate_residuals_with_gene_shift",
        control_label=control_label,
        control_cell_count=source.cell_ids.size,
        control_gene_count=gene_ids.size,
        control_cell_ids_sha256=source.cell_ids_sha256,
        control_gene_ids_sha256=ordered_strings_sha256(source.gene_ids),
        gene_ordering="lexicographic Ensembl gene identifier",
        covariates=CONTROL_RESIDUAL_COVARIATES,
        immediate_early_genes_present=source.present_iegs,
        immediate_early_genes_missing=source.missing_iegs,
        covariate_regression_includes_intercept=True,
        expression_shift_nonnegative=True,
        residuals_sha256=typed_array_sha256(residuals),
        regression_coefficients_sha256=typed_array_sha256(coefficients),
        gene_shifts_sha256=typed_array_sha256(shifts),
    )
    return ControlResiduals(
        residuals=residuals,
        cell_ids=source.cell_ids,
        gene_ids=gene_ids,
        regression_coefficients=coefficients,
        gene_shifts=shifts,
        metadata=metadata,
    )


def _load_control_residual_tensor(
    residuals: np.ndarray,
    config: ControlProgramBankConfig,
    *,
    device: str,
) -> torch.Tensor:
    """Validate residuals and transfer them to the execution device once."""
    values = np.asarray(residuals, dtype=np.float32, order="C")
    if values.ndim != 2 or min(values.shape) < 2:
        raise ValueError("control residuals must be a two-dimensional matrix")
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError("control residuals must be finite and non-negative")

    configure_cuda_determinism(config.random_seed)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the accepted control-program build")

    return torch.from_numpy(values).to(
        device=device,
        dtype=torch.float32,
    )


def _cluster_programs(
    candidates: np.ndarray, config: ControlProgramBankConfig, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster pooled NMF factors and select the lowest verified squared error.

    The seeded k-means++ sampler runs on the host. CUDA computes assignments
    and centroids. Lean checks each final partition against the original
    binary32 candidates. Equal inertias keep the first start.
    """
    if device.type != "cuda":
        raise ValueError("Consensus clustering requires CUDA")
    points = torch.from_numpy(candidates).to(device)
    rng = np.random.RandomState(config.random_seed)
    best = None
    best_inertia: int | None = None
    for _ in range(config.consensus_initializations):
        initial, _ = kmeans_plusplus(
            candidates, n_clusters=config.nominal_components, random_state=rng
        )
        result = exact_kmeans(
            points,
            torch.from_numpy(initial).to(device),
            max_iterations=config.consensus_max_iterations,
        )
        inertia = certify_kmeans(points, result)
        if best_inertia is None or inertia < best_inertia:
            best, best_inertia = result, inertia
    if best is None:
        raise ArithmeticError("No verified consensus partition")
    return best.labels.cpu().numpy().astype(np.int32), best.centers.cpu().numpy()


def _fit_control_programs_tensor(
    values: torch.Tensor,
    config: ControlProgramBankConfig,
) -> ControlProgramFit:
    """Fit every NMF restart from one resident residual tensor."""
    if values.ndim != 2 or values.dtype != torch.float32:
        raise ValueError("resident control residuals must be a float32 matrix")

    cells, genes = values.shape
    restarts = config.restarts
    components = config.nominal_components

    usages = (
        torch.abs(
            torch.randn(
                restarts,
                cells,
                components,
                device=values.device,
                dtype=torch.float32,
            )
        )
        * 0.1
    )
    programs = (
        torch.abs(
            torch.randn(
                restarts,
                components,
                genes,
                device=values.device,
                dtype=torch.float32,
            )
        )
        * 0.1
    )

    l1_usage = config.usage_regularization * config.l1_ratio
    l2_usage = config.usage_regularization * (1.0 - config.l1_ratio)
    l1_program = config.program_regularization * config.l1_ratio
    l2_program = config.program_regularization * (1.0 - config.l1_ratio)

    update_programs = (
        torch.compile(_update_programs) if config.compile_updates else _update_programs
    )
    update_usages = (
        torch.compile(_update_usages) if config.compile_updates else _update_usages
    )

    completed_iterations = 0
    epsilon = 1.0e-9

    for iteration in range(config.max_iterations):
        programs = update_programs(
            programs,
            usages,
            values,
            epsilon,
            l1_program,
            l2_program,
        )
        usages = update_usages(
            usages,
            programs,
            values,
            epsilon,
            l1_usage,
            l2_usage,
        )

        programs = torch.nan_to_num(
            programs,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        usages = torch.nan_to_num(
            usages,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        programs.clamp_(min=epsilon, max=1.0e4)
        usages.clamp_(min=epsilon, max=1.0e4)

        completed_iterations = iteration + 1
        if iteration % 10 == 0 or iteration == config.max_iterations - 1:
            error = _root_mean_square_error(values, usages, programs)
            if float(error.mean().item()) < config.tolerance:
                break

    program_array = programs.detach().cpu().numpy().astype(np.float32, copy=False)
    norms = np.linalg.norm(program_array, axis=2, keepdims=True) + 1.0e-8
    programs_all = (program_array / norms).reshape(
        restarts * components,
        genes,
    )

    labels, centers = _cluster_programs(programs_all, config, values.device)

    coverage = np.zeros(components, dtype=np.float32)
    for restart in range(restarts):
        start = restart * components
        stop = start + components
        coverage[np.unique(labels[start:stop])] += 1.0
    coverage /= float(restarts)

    stable_indices = np.flatnonzero(coverage >= config.minimum_run_coverage)
    if stable_indices.size == 0:
        raise ValueError("run-coverage filtering retained no control programs")

    return ControlProgramFit(
        programs=np.clip(centers[stable_indices].T, 0.0, None).astype(np.float32),
        programs_all=np.asarray(programs_all, dtype=np.float32),
        cluster_assignments=labels,
        run_coverage=coverage,
        completed_iterations=completed_iterations,
    )


def fit_control_programs(
    residuals: np.ndarray,
    config: ControlProgramBankConfig,
    *,
    device: str,
) -> ControlProgramFit:
    """Fit batched NMF and verify the GPU consensus for each seeded start."""
    values = _load_control_residual_tensor(
        residuals,
        config,
        device=device,
    )
    return _fit_control_programs_tensor(values, config)


def fit_control_program_bank(
    residuals: np.ndarray,
    config: ControlProgramBankConfig,
    *,
    device: str,
) -> ControlProgramBankFit:
    """Fit and diagnose cNMF while measuring its single-upload GPU execution."""
    cuda_device = torch.device(device) if device.startswith("cuda") else None
    if cuda_device is not None:
        torch.cuda.synchronize(cuda_device)
        torch.cuda.reset_peak_memory_stats(cuda_device)

    started_at = perf_counter()
    values = _load_control_residual_tensor(
        residuals,
        config,
        device=device,
    )
    fit = _fit_control_programs_tensor(values, config)

    reconstruction_coefficients, reconstruction_rmse = _fit_consensus_reconstruction(
        values,
        fit.programs,
        max_iterations=config.max_iterations,
        epsilon=1.0e-9,
    )

    if cuda_device is not None:
        torch.cuda.synchronize(cuda_device)
        peak_device_memory_bytes = torch.cuda.max_memory_allocated(cuda_device)
        input_transfer_count = 1
        input_transfer_bytes = values.numel() * values.element_size()
    else:
        peak_device_memory_bytes = 0
        input_transfer_count = 0
        input_transfer_bytes = 0

    elapsed_seconds = perf_counter() - started_at

    return ControlProgramBankFit(
        programs=fit.programs,
        programs_all=fit.programs_all,
        cluster_assignments=fit.cluster_assignments,
        run_coverage=fit.run_coverage,
        completed_iterations=fit.completed_iterations,
        reconstruction_coefficients=reconstruction_coefficients,
        reconstruction_rmse=reconstruction_rmse,
        elapsed_seconds=elapsed_seconds,
        input_transfer_count=input_transfer_count,
        input_transfer_bytes=input_transfer_bytes,
        peak_device_memory_bytes=peak_device_memory_bytes,
    )


def load_control_residuals(
    residuals_path: FileSource,
    residuals_metadata_path: Path | BinaryInput,
    panel: ControlProgramPanel,
) -> ControlResiduals:
    """Load the exact, validated residualization record used by the bank."""
    residual_metadata = ControlResidualsMetadata.model_validate_json(
        residuals_metadata_path.read_bytes()
    )
    with (
        open_binary(residuals_path) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        required = {
            "residuals",
            "cell_ids",
            "gene_ids",
            "regression_coefficients",
            "gene_shifts",
        }
        if set(archive.files) != required:
            raise ValueError("control residual archive has an unexpected schema")
        loaded = ControlResiduals(
            residuals=np.asarray(archive["residuals"], dtype=np.float32),
            cell_ids=np.asarray(archive["cell_ids"]).astype(str),
            gene_ids=np.asarray(archive["gene_ids"]).astype(str),
            regression_coefficients=np.asarray(
                archive["regression_coefficients"], dtype=np.float32
            ),
            gene_shifts=np.asarray(archive["gene_shifts"], dtype=np.float32),
            metadata=residual_metadata,
        )
    _validate_residual_archive(loaded, panel)
    return loaded


def build_control_program_bank(
    residuals_path: FileSource,
    residuals_metadata_path: Path | BinaryInput,
    panel_path: Path | BinaryInput,
    config: ControlProgramBankConfig,
    *,
    device: str = "cuda",
) -> tuple[
    ControlProgramBankFit,
    np.ndarray,
    np.ndarray,
    ControlProgramBankMetadata,
]:
    """Validate residual inputs, run accepted cNMF, and bind the stable bank."""
    panel = ControlProgramPanel.model_validate_json(panel_path.read_bytes())
    loaded = load_control_residuals(residuals_path, residuals_metadata_path, panel)
    residual_metadata = loaded.metadata
    fit = fit_control_program_bank(
        loaded.residuals,
        config,
        device=device,
    )
    realized_rank = int(fit.programs.shape[1])
    metadata = ControlProgramBankMetadata(
        method="gpu_batched_cnmf_gpu_exact_consensus",
        producer_recipe=reviewed_control_program_recipe(),
        control_cell_count=int(loaded.residuals.shape[0]),
        control_gene_count=int(loaded.residuals.shape[1]),
        nominal_rank=config.nominal_components,
        realized_rank=realized_rank,
        restarts=config.restarts,
        max_iterations=config.max_iterations,
        completed_iterations=fit.completed_iterations,
        random_seed=config.random_seed,
        program_regularization=config.program_regularization,
        usage_regularization=config.usage_regularization,
        l1_ratio=config.l1_ratio,
        minimum_run_coverage=config.minimum_run_coverage,
        factorization_backend=config.factorization_backend,
        consensus_backend=config.consensus_backend,
        consensus_initializations=config.consensus_initializations,
        elapsed_seconds=fit.elapsed_seconds,
        input_transfer_count=fit.input_transfer_count,
        input_transfer_bytes=fit.input_transfer_bytes,
        peak_device_memory_bytes=fit.peak_device_memory_bytes,
        control_cell_ids_sha256=residual_metadata.control_cell_ids_sha256,
        control_gene_ids_sha256=residual_metadata.control_gene_ids_sha256,
        programs_sha256=typed_array_sha256(fit.programs),
        programs_all_sha256=typed_array_sha256(fit.programs_all),
        cluster_assignments_sha256=typed_array_sha256(fit.cluster_assignments),
        reconstruction_coefficients_sha256=typed_array_sha256(
            fit.reconstruction_coefficients
        ),
        reconstruction_rmse_sha256=typed_array_sha256(fit.reconstruction_rmse),
        mean_reconstruction_rmse=float(fit.reconstruction_rmse.mean()),
        maximum_reconstruction_rmse=float(fit.reconstruction_rmse.max()),
        run_coverage=tuple(float(value) for value in fit.run_coverage),
    )
    return fit, loaded.cell_ids, loaded.gene_ids, metadata


def write_control_residuals(
    destination: Path,
    metadata_destination: Path,
    result: ControlResiduals,
) -> None:
    """Persist one residualization result with deterministic NPZ bytes."""
    write_deterministic_npz(
        destination,
        residuals=result.residuals,
        cell_ids=result.cell_ids,
        gene_ids=result.gene_ids,
        regression_coefficients=result.regression_coefficients,
        gene_shifts=result.gene_shifts,
    )
    write_bytes_atomic(metadata_destination, model_json_bytes(result.metadata))


def write_control_program_bank(
    destination: Path,
    metadata_destination: Path,
    fit: ControlProgramBankFit,
    cell_ids: np.ndarray,
    gene_ids: np.ndarray,
    metadata: ControlProgramBankMetadata,
) -> None:
    """Persist one role-named cNMF bank without dimension-specific aliases."""
    write_deterministic_npz(
        destination,
        programs=fit.programs,
        programs_all=fit.programs_all,
        cluster_assignments=fit.cluster_assignments,
        run_coverage=fit.run_coverage,
        reconstruction_coefficients=fit.reconstruction_coefficients,
        reconstruction_rmse=fit.reconstruction_rmse,
        cell_ids=cell_ids,
        gene_ids=gene_ids,
    )
    write_bytes_atomic(metadata_destination, model_json_bytes(metadata))


def write_deterministic_npz(destination: Path, **arrays: np.ndarray) -> None:
    """Write sorted NumPy members with fixed ZIP metadata for stable bytes."""
    with atomic_output(destination) as temporary:
        with zipfile.ZipFile(
            temporary,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        ) as archive:
            for name in sorted(arrays):
                buffer = BytesIO()
                np.lib.format.write_array(
                    buffer,
                    np.asarray(arrays[name]),
                    allow_pickle=False,
                )
                member = zipfile.ZipInfo(
                    f"{name}.npy",
                    date_time=(1980, 1, 1, 0, 0, 0),
                )
                member.compress_type = zipfile.ZIP_DEFLATED
                member.external_attr = 0o600 << 16
                archive.writestr(
                    member,
                    buffer.getvalue(),
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )


def _zscore(values: np.ndarray) -> np.ndarray:
    """Apply the exact population standardization used by the accepted builder."""
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    mean = np.nanmean(array)
    filled = np.where(np.isnan(array), mean, array)
    standard_deviation = np.nanstd(filled) + 1.0e-9
    return ((filled - mean) / standard_deviation).astype(np.float32)


def _validate_slim_atlas(
    atlas: FastH5ADLoader,
    metadata: SlimAtlasMetadata,
) -> None:
    """Reject a noncanonical expression surface or an altered atlas axis."""
    if metadata.expression_surface != CANONICAL_EXPRESSION_SURFACE:
        raise ValueError("control residuals require the canonical log1p_cp10k surface")
    if metadata.target_sum != CANONICAL_TARGET_SUM:
        raise ValueError(
            "control residuals require a 10,000-count normalization target"
        )
    if atlas.n_obs != metadata.selected_cell_count:
        raise ValueError("slim-atlas cell count differs from its canonical metadata")
    if atlas.n_vars != metadata.gene_count:
        raise ValueError("slim-atlas gene count differs from its canonical metadata")
    cell_ids = tuple(str(value) for value in atlas.obs_names.tolist())
    gene_ids = tuple(str(value) for value in atlas.var_names.tolist())
    if ordered_strings_sha256(cell_ids) != metadata.selected_cell_ids_sha256:
        raise ValueError("slim-atlas cell axis differs from its canonical metadata")
    if ordered_strings_sha256(gene_ids) != metadata.gene_ids_sha256:
        raise ValueError("slim-atlas gene axis differs from its canonical metadata")


def _fit_consensus_reconstruction(
    values: torch.Tensor,
    programs: np.ndarray,
    *,
    max_iterations: int,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit nonnegative control-cell coefficients against the final consensus bank."""
    program_tensor = torch.from_numpy(programs.T).to(
        device=values.device,
        dtype=torch.float32,
    )
    usages = torch.full(
        (1, values.shape[0], program_tensor.shape[0]),
        0.1,
        device=values.device,
        dtype=torch.float32,
    )
    batched_programs = program_tensor.unsqueeze(0)
    # With fixed programs H, only W changes in W *= (X Hᵀ) / (W H Hᵀ + ε).
    # Joint NMF above still recomputes both products after every H update.
    transpose = batched_programs.transpose(1, 2)
    numerator = torch.matmul(values.unsqueeze(0), transpose)
    gram = torch.matmul(batched_programs, transpose)
    for _ in range(max_iterations):
        usages = usages * (numerator / (torch.matmul(usages, gram) + epsilon))
        usages = torch.nan_to_num(usages, nan=0.0, posinf=0.0, neginf=0.0)
        usages.clamp_(min=epsilon, max=1.0e4)
    coefficients = usages[0]
    reconstructed = torch.matmul(coefficients, program_tensor)
    reconstruction_rmse = torch.sqrt(
        torch.mean(torch.square(values - reconstructed), dim=1)
    )
    return (
        coefficients.detach().cpu().numpy().astype(np.float32, copy=False),
        reconstruction_rmse.detach().cpu().numpy().astype(np.float32, copy=False),
    )


def _update_programs(
    programs: torch.Tensor,
    usages: torch.Tensor,
    values: torch.Tensor,
    epsilon: float,
    l1_penalty: float,
    l2_penalty: float,
) -> torch.Tensor:
    """Apply one multiplicative update to all restart-specific programs."""
    transposed = usages.transpose(1, 2)
    numerator = torch.matmul(transposed, values.unsqueeze(0))
    denominator = torch.matmul(torch.matmul(transposed, usages), programs)
    return programs * (
        numerator / (denominator + l1_penalty + l2_penalty * programs + epsilon)
    )


def _update_usages(
    usages: torch.Tensor,
    programs: torch.Tensor,
    values: torch.Tensor,
    epsilon: float,
    l1_penalty: float,
    l2_penalty: float,
) -> torch.Tensor:
    """Apply one multiplicative update to all restart-specific cell usages."""
    transposed = programs.transpose(1, 2)
    numerator = torch.matmul(values.unsqueeze(0), transposed)
    denominator = torch.matmul(usages, torch.matmul(programs, transposed))
    return usages * (
        numerator / (denominator + l1_penalty + l2_penalty * usages + epsilon)
    )


def _root_mean_square_error(
    values: torch.Tensor,
    usages: torch.Tensor,
    programs: torch.Tensor,
) -> torch.Tensor:
    """Compute one reconstruction error per restart without a full 3D result."""
    value_norm = values.square().sum()
    cross = torch.einsum("rcp,cg,rpg->r", usages, values, programs)
    usage_gram = torch.matmul(usages.transpose(1, 2), usages)
    program_gram = torch.matmul(programs, programs.transpose(1, 2))
    reconstruction_norm = (usage_gram * program_gram).sum(dim=(1, 2))
    squared_error = torch.clamp_min(
        value_norm - 2.0 * cross + reconstruction_norm,
        0.0,
    )
    return torch.sqrt(squared_error / values.numel())


def _validate_residual_archive(
    loaded: ControlResiduals,
    panel: ControlProgramPanel,
) -> None:
    """Reject altered residual arrays, axes, panel identity, or shapes."""
    _validate_residual_contract(loaded.metadata, panel)
    _validate_residual_shapes(loaded)
    if tuple(loaded.gene_ids.tolist()) != tuple(sorted(panel.selected_gene_ids)):
        raise ValueError("control residual gene axis differs from the typed panel")
    _validate_residual_digests(loaded)


def _validate_residual_contract(
    metadata: ControlResidualsMetadata,
    panel: ControlProgramPanel,
) -> None:
    """Require residual metadata to describe the supplied control panel."""
    if metadata.control_cell_count != panel.fitted_cell_count:
        raise ValueError("control residual cell count differs from the typed panel")
    if metadata.control_cell_ids_sha256 != panel.fitted_cell_ids_sha256:
        raise ValueError("control residual cell axis differs from the typed panel")
    if metadata.control_gene_count != panel.selected_gene_count:
        raise ValueError("control residual gene count differs from the typed panel")


def _validate_residual_shapes(loaded: ControlResiduals) -> None:
    """Require every residual archive member to have its declared shape."""
    metadata = loaded.metadata
    if loaded.residuals.shape != (
        metadata.control_cell_count,
        metadata.control_gene_count,
    ):
        raise ValueError("control residual shape differs from its metadata")
    if loaded.cell_ids.shape != (metadata.control_cell_count,):
        raise ValueError("control residual cell axis differs from its metadata")
    if loaded.gene_ids.shape != (metadata.control_gene_count,):
        raise ValueError("control residual gene axis differs from its metadata")
    expected_coefficient_shape = (
        len(CONTROL_RESIDUAL_COVARIATES) + 1,
        len(loaded.gene_ids),
    )
    if loaded.regression_coefficients.shape != expected_coefficient_shape:
        raise ValueError("control regression coefficient shape differs from metadata")
    if loaded.gene_shifts.shape != (len(loaded.gene_ids),):
        raise ValueError("control gene-shift shape differs from metadata")


def _validate_residual_digests(loaded: ControlResiduals) -> None:
    """Recompute every immutable digest stored beside the residual archive."""
    metadata = loaded.metadata
    if (
        ordered_strings_sha256(tuple(loaded.cell_ids.tolist()))
        != metadata.control_cell_ids_sha256
    ):
        raise ValueError("control residual cell-axis digest changed")
    if (
        ordered_strings_sha256(tuple(loaded.gene_ids.tolist()))
        != metadata.control_gene_ids_sha256
    ):
        raise ValueError("control residual gene-axis digest changed")
    if typed_array_sha256(loaded.residuals) != metadata.residuals_sha256:
        raise ValueError("control residual values changed")
    if (
        typed_array_sha256(loaded.regression_coefficients)
        != metadata.regression_coefficients_sha256
    ):
        raise ValueError("control regression coefficients changed")
    if typed_array_sha256(loaded.gene_shifts) != metadata.gene_shifts_sha256:
        raise ValueError("control gene shifts changed")
