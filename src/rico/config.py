"""Define validated settings consumed by MANTRA's VIPER stages."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from viper.config import (
    BuildConfig as ViperBuildConfig,
)
from viper.config import (
    HttpConfig as ViperHttpConfig,
)
from viper.http import HttpRequestSpec, HttpRetrievalPolicy

from rico.types import CellLine, RefitScope


class Aria2Config(ViperHttpConfig):
    """Configure the bounded parallel transport used for large source files."""

    connections: int = Field(
        default=4,
        ge=1,
        le=16,
        description="Parallel HTTP connections opened for one atlas download.",
    )
    retries: int = Field(
        default=20,
        ge=1,
        description="Maximum transfer attempts before the download fails.",
    )
    retry_wait_seconds: int = Field(
        default=5,
        ge=0,
        description="Seconds aria2c waits between failed transfer attempts.",
    )
    connection_timeout_seconds: int = Field(
        default=60,
        ge=1,
        description="Maximum idle connection time accepted by aria2c.",
    )


class FormPostConfig(ViperHttpConfig):
    """Configure one provider form POST without embedding it in transport code."""

    form: dict[str, str] = Field(
        min_length=1,
        description="Non-secret form fields submitted to the reviewed provider URL.",
    )
    connection_timeout_seconds: int = Field(
        default=120,
        ge=1,
        description="Maximum connection and response idle time for the POST request.",
    )


class CellQcConfig(ViperBuildConfig):
    """Fit the three QC intervals on controls and retain every treated cell."""

    control_label: str = Field(
        default="non-targeting",
        min_length=1,
        description="Only cells with this atlas gene label define and undergo QC.",
    )

    median_absolute_deviations: float = Field(
        default=5.0,
        gt=0.0,
        description="Symmetric MAD distance allowed for every declared QC metric.",
    )
    chunk_size: int = Field(
        default=1024,
        gt=0,
        description="Number of expression rows read together while computing QC metrics.",
    )


class SlimAtlasConfig(ViperBuildConfig):
    """Configure the canonical reduced H5AD written from selected cells."""

    chunk_size: int = Field(
        default=2048,
        gt=0,
        description="Maximum number of raw cells read per normalization block.",
    )
    target_sum: float = Field(
        default=10_000.0,
        gt=0.0,
        description="Per-cell count total applied before the log1p transform.",
    )
    obs_fields: tuple[str, ...] = Field(
        default=(
            "gene",
            "gene_id",
            "gene_transcript",
            "sgID_AB",
            "mitopercent",
        ),
        description="Ordered cell annotations retained in the canonical slim H5AD.",
    )
    var_fields: tuple[str, ...] = Field(
        default=("gene_name",),
        description="Ordered gene identifiers retained in the canonical slim H5AD.",
    )


class CellLineConfig(BaseModel):
    """Bind a biological context to its verified atlas and metadata policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cell_line: CellLine
    atlas_stage_id: str = Field(min_length=1)
    atlas_filename: str = Field(min_length=1)
    atlas_request: HttpRequestSpec
    atlas_policy: HttpRetrievalPolicy
    slim_atlas: SlimAtlasConfig
    response_intersection_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="Expected ordered GEARS intersection with the selected atlas; None requires complete coverage.",
    )

    @model_validator(mode="after")
    def require_pinned_atlas(self) -> Self:
        """Reject unpinned downloads or an insufficient transport bound."""
        size = self.atlas_request.expected_body_bytes
        if size is None or self.atlas_request.expected_body_sha256 is None:
            raise ValueError("cell-line atlas requires an exact byte count and SHA-256")
        if size > self.atlas_policy.max_body_bytes:
            raise ValueError("atlas download exceeds the declared retrieval bound")
        return self


class ImmediateEarlyGeneConfig(ViperBuildConfig):
    """Declare the retained MANTRA source of the core IEG blacklist."""

    source_repository: str = Field(
        default="https://github.com/pvd232/MANTRA.git",
        min_length=1,
        description="Remote repository that owns the downloaded IEG declaration.",
    )
    source_commit: str = Field(
        default="83af6df07a3958307b33bcd80b93592e80acbe51",
        pattern=r"^[0-9a-f]{40}$",
        description="Legacy MANTRA commit that owns the retained IEG sequence.",
    )
    source_path: str = Field(
        default="src/mantra/sota/programs/discovery/run_programs_state.py",
        min_length=1,
        description="Repository-relative Python source that declares IEG_CORE.",
    )
    expected_source_sha256: str = Field(
        default="aca6f052762c5e244a4405b6efbc328618e2eba786212aa6b99af39848428af2",
        pattern=r"^[0-9a-f]{64}$",
        description="Required SHA-256 of the downloaded Python source bytes.",
    )
    expected_source_bytes: int = Field(
        default=33_705,
        gt=0,
        description="Required byte count of the downloaded Python source.",
    )


class ControlProgramPanelConfig(ViperBuildConfig):
    """Configure control-cell Seurat v3 ranking for program discovery."""

    control_label: str = Field(
        default="non-targeting",
        min_length=1,
        description="Perturbation label that identifies fitted control cells.",
    )
    n_top_genes: int = Field(
        default=2_000,
        gt=0,
        description="Number of highest-ranked eligible genes retained.",
    )
    span: float = Field(
        default=0.3,
        gt=0.0,
        le=1.0,
        description="LOESS span used by Scanpy's Seurat v3 implementation.",
    )


class GenePanelConfig(ControlProgramPanelConfig):
    """Configure the distinct control and GEARS response gene panels."""

    archive_member: str = Field(
        default="replogle_k562_essential/perturb_processed.h5ad",
        min_length=1,
        description="ZIP member containing the official GEARS K562 benchmark H5AD.",
    )
    expected_gene_count: int = Field(
        default=5_000,
        gt=0,
        description="Number of ordered response genes required from the benchmark.",
    )
    expected_gene_ids_sha256: str = Field(
        default="af345fc99eb0dadc0b5c714d690a6820dda014117a206800dd93bb82ff99800a",
        pattern=r"^[0-9a-f]{64}$",
        description="Expected digest of the ordered GEARS Ensembl gene identifiers.",
    )
    source_archive_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 required from the official GEARS source archive.",
    )
    expected_intersection_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="Expected ordered intersection of GEARS and atlas Ensembl identifiers; None requires every source gene.",
    )


class PriorSourceRestoreConfig(ViperBuildConfig):
    """Bind a restored primitive-source file to its reviewed byte identity."""

    source_id: str = Field(
        min_length=1,
        description="Stable primitive-source identity recorded in the source catalog.",
    )
    source_version: str = Field(
        min_length=1,
        description="Provider release, accession, or reviewed acquisition identity.",
    )
    expected_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Required SHA-256 digest of the complete restored file.",
    )
    expected_bytes: int = Field(
        gt=0,
        description="Required byte count of the complete restored file.",
    )


class ControlProgramBankConfig(ViperBuildConfig):
    """Configure the accepted K562 control-program cNMF build."""

    control_label: str = Field(
        default="non-targeting",
        min_length=1,
        description="Perturbation label whose selected cells define the control population.",
    )
    nominal_components: int = Field(
        default=30,
        gt=0,
        description="Programs fitted in each NMF restart before stability filtering.",
    )
    restarts: int = Field(
        default=12,
        gt=1,
        description="Parallel GPU NMF restarts used to estimate program stability.",
    )
    max_iterations: int = Field(
        default=500,
        gt=0,
        description="Maximum multiplicative-update iterations in each NMF restart.",
    )
    tolerance: float = Field(
        default=1.0e-4,
        gt=0.0,
        description="Root-mean-square reconstruction threshold for early convergence.",
    )
    random_seed: int = Field(
        default=9,
        ge=0,
        description="Seed shared by NMF initialization and consensus clustering.",
    )
    program_regularization: float = Field(default=10.0, ge=0.0)
    usage_regularization: float = Field(default=0.0, ge=0.0)
    l1_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    consensus_initializations: int = Field(default=10, gt=0)
    minimum_run_coverage: float = Field(default=0.7, gt=0.0, le=1.0)
    factorization_backend: Literal["gpu"] = Field(
        default="gpu",
        description="Verified GPU-resident batched NMF execution profile.",
    )
    consensus_max_iterations: int = Field(default=300, gt=0)
    consensus_backend: Literal["gpu_exact"] = Field(
        default="gpu_exact",
        description="CUDA Lloyd iterations with exact centroid sums and Lean verification.",
    )
    compile_updates: bool = Field(
        default=True,
        description="Whether torch.compile optimizes the repeated NMF update kernels.",
    )


class ControlStateProjectionConfig(ViperBuildConfig):
    """Configure cellwise NNLS projection onto the accepted control programs."""

    control_label: str = Field(
        default="non-targeting",
        min_length=1,
        description="Atlas perturbation label identifying canonical control cells.",
    )
    max_iterations: int = Field(
        default=500,
        gt=0,
        description="Maximum projected-gradient iterations for each NNLS batch.",
    )
    tolerance: float = Field(
        default=1.0e-5,
        gt=0.0,
        description="Maximum final coefficient update and KKT residual for NNLS convergence.",
    )


class MatchedControlTransportConfig(ViperBuildConfig):
    """Configure GPU Sinkhorn matching in the control state space."""

    whiten: bool = Field(
        default=True,
        description="Whiten control-program coefficients before transport, using only controls to estimate covariance.",
    )
    epsilon: float = Field(
        default=0.5,
        gt=0.0,
        description="Entropic regularization applied to the transport cost.",
    )
    marginal_relaxation: float = Field(
        default=1.0,
        gt=0.0,
        description="KL relaxation strength for unbalanced transport marginals.",
    )
    iterations: int = Field(
        default=60,
        gt=0,
        description="Sinkhorn scaling iterations executed for every batch.",
    )
    convergence_tolerance: float = Field(
        default=1.0e-5,
        gt=0.0,
        description="Largest final scaling update considered converged.",
    )
    cost_scale: float = Field(
        default=1.0,
        gt=0.0,
        description="Multiplier applied to squared control distances.",
    )
    whitening_ridge: float = Field(
        default=1.0e-4,
        ge=0.0,
        description="Diagonal ridge added to the control-state covariance.",
    )


class ResponseGeometryConfig(ViperBuildConfig):
    """FIT perturbation means define the basis and three separate SVD projections.

    The annotation regression predicts the Family coordinates. MIL uses
    the cell coordinates for attention and the anchors for retrieval.
    """

    frame_width: int = Field(default=256, gt=0)
    basis_width: int = Field(default=128, gt=0)
    family_width: Literal[64, 128] = 64
    family_whiten: bool = True
    cell_width: int = Field(
        default=64,
        gt=0,
        le=64,
        description="Cell response coordinates carried by the 64-channel regulatory graph.",
    )
    anchor_width: int = Field(
        default=128,
        gt=0,
        multiple_of=4,
        description="Teacher key width shared across four attention heads.",
    )
    farthest_cells: int = Field(
        default=192,
        gt=0,
        description="Maximum cells retained per FIT perturbation when sampling by distance from the mean.",
    )

    @model_validator(mode="after")
    def validate_widths(self) -> Self:
        if self.basis_width > self.frame_width:
            raise ValueError("Response basis cannot exceed the fitted QR frame")
        if (
            max(self.family_width, self.cell_width, self.anchor_width)
            > self.basis_width
        ):
            raise ValueError("Each projection must fit within the response basis")
        return self


class ResponseSettings(ViperBuildConfig):
    """Choose the reference expression subtracted from treated cells.

    Matched responses use a transport-weighted average for each cell.
    Global responses subtract the same mean of QC-passing controls from
    every cell. The scoring target always uses the global mean.
    """

    subtraction: Literal["matched", "global"] = "matched"
    projection: ControlStateProjectionConfig = ControlStateProjectionConfig(
        max_iterations=1500
    )
    transport: MatchedControlTransportConfig = MatchedControlTransportConfig()
    geometry: ResponseGeometryConfig = ResponseGeometryConfig()


class ResponseProgramBankConfig(ViperBuildConfig):
    """Configure response-program fitting and coefficient projection."""

    refit_scope: RefitScope = Field(
        default="fit_and_tune",
        description="Response-bearing splits allowed to fit the response-program dictionary.",
    )
    expected_gene_count: int = Field(default=5_000, gt=0)
    component_count: int = Field(default=210, gt=0)
    coefficient_threshold: float = Field(default=0.15, ge=0.0)
    dictionary_ridge: float = Field(default=1.0e-3, gt=0.0)
    projection_ridge: float = Field(
        default=1.0e-3,
        gt=0,
        allow_inf_nan=False,
        description="Penalty for projecting FIT means onto the centered Hopfield decoder.",
    )
    initialization: Literal["signed_svd"] = "signed_svd"
    coefficient_solver: Literal["soft_thresholded_projection"] = (
        "soft_thresholded_projection"
    )


class ResponseTargetBundleConfig(ViperBuildConfig):
    """Configure the shared response targets and legal hold-shift projection."""

    refit_scope: RefitScope = Field(
        default="fit_and_tune",
        description="Response-bearing splits allowed when refitting the selected hold-shift map.",
    )
    control_label: str = Field(
        default="non-targeting",
        min_length=1,
        description="Perturbation label whose cells define global-control truth.",
    )
    ridge_penalties: tuple[float, ...] = Field(
        default=(0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0),
        min_length=1,
        description="Ridge penalties compared on tune gene-shift correlation.",
    )
    identity_tolerance: float = Field(
        default=1.0e-5,
        ge=0.0,
        description="Largest accepted fit/tune target-identity error.",
    )


class GzipDecompressionConfig(ViperBuildConfig):
    """Bind one gzip expansion to the reviewed identity of its complete output."""

    expected_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Required SHA-256 digest of the complete decompressed file.",
    )
    expected_bytes: int = Field(
        gt=0,
        description="Required byte count of the complete decompressed file.",
    )


class ProteinDomainConfig(ViperBuildConfig):
    """Configure deterministic protein-domain vocabulary construction."""

    maximum_document_fraction: float = Field(
        default=0.30,
        gt=0.0,
        le=1.0,
        description="Largest catalog fraction allowed to share a retained domain.",
    )
    maximum_dimensions: int = Field(
        default=512,
        gt=0,
        description="Maximum number of rare domains retained as matrix columns.",
    )
    maximum_active_per_gene: int = Field(
        default=32,
        gt=0,
        description="Maximum rarest retained domains active in one gene row.",
    )
    maximum_duplicate_rate: float = Field(
        default=0.01,
        ge=0.0,
        le=1.0,
        description="Largest accepted duplicate rate among covered domain rows.",
    )
