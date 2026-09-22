"""Define validated settings consumed by MANTRA's VIPER stages."""

from typing import Literal

from pydantic import Field
from viper.config import (
    BuildConfig as ViperBuildConfig,
)
from viper.config import (
    DiagnosticConfig as ViperDiagnosticConfig,
)
from viper.config import (
    HttpConfig as ViperHttpConfig,
)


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
    """Configure the single cell-selection policy shared by all consumers."""

    mitochondrial_ceiling_percent: float = Field(
        default=15.0,
        ge=0.0,
        le=100.0,
        description="Inclusive upper bound for mitochondrial count percentage.",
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


class PriorInventoryConfig(ViperDiagnosticConfig):
    """Bind the prior inventory to the retained legacy provenance revision."""

    legacy_source_commit: str = Field(
        default="6bedf04247d76738ff57ff51153166bde9757c10",
        pattern=r"^[0-9a-f]{40}$",
        description="Legacy MANTRA commit containing the inventoried provenance records.",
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


class ControlResidualsConfig(ViperBuildConfig):
    """Configure the accepted K562 control-expression residualization."""

    control_label: str = Field(
        default="non-targeting",
        min_length=1,
        description="Perturbation label whose selected cells define the fitted population.",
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
    consensus_backend: Literal["cpu"] = Field(
        default="cpu",
        description="Deterministic seeded CPU KMeans required for baseline builds.",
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
        description="Largest coefficient update accepted as NNLS convergence.",
    )


class MatchedControlTransportConfig(ViperBuildConfig):
    """Configure GPU Sinkhorn matching in the ctrl19 state space."""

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
        description="Multiplier applied to squared ctrl19 distances.",
    )
    whitening_ridge: float = Field(
        default=1.0e-4,
        ge=0.0,
        description="Diagonal ridge added to the control-state covariance.",
    )


class ResponseProgramBankConfig(ViperBuildConfig):
    """Configure response-program fitting and coefficient projection."""

    expected_gene_count: int = Field(default=5_000, gt=0)
    component_count: int = Field(default=210, gt=0)
    coefficient_threshold: float = Field(default=0.15, ge=0.0)
    dictionary_ridge: float = Field(default=1.0e-3, gt=0.0)
    initialization: Literal["signed_svd"] = "signed_svd"
    coefficient_solver: Literal["soft_thresholded_projection"] = (
        "soft_thresholded_projection"
    )


class ResponseCoordinateConfig(ViperBuildConfig):
    """Configure response-coordinate decoder fitting."""

    component_count: int = Field(default=210, gt=0)
    encoding_ridge: float = Field(default=1.0e-3, gt=0.0)


class ResponseBlockConfig(ViperBuildConfig):
    """Configure the Phase 0 response-block definition reconstruction."""

    component_count: int = Field(
        default=210,
        gt=0,
        description="Ordered response-program dimensions rotated before pole splitting.",
    )
    block_count: int = Field(
        default=16,
        gt=1,
        description="Hard and semantic response blocks fitted on signed program poles.",
    )
    varimax_gamma: float = Field(
        default=1.0,
        ge=0.0,
        description="Orthomax gamma used by the historical varimax rotation.",
    )
    varimax_max_iterations: int = Field(
        default=32,
        gt=0,
        description="Maximum singular-value updates used to fit the varimax rotation.",
    )
    varimax_tolerance: float = Field(
        default=1.0e-5,
        gt=0.0,
        description="Relative objective improvement required for another varimax update.",
    )
    standard_deviation_epsilon: float = Field(
        default=1.0e-6,
        gt=0.0,
        description="Stabilizer added while standardizing signed-pole coefficients.",
    )
    normalization_epsilon: float = Field(
        default=1.0e-8,
        gt=0.0,
        description="Smallest accepted column norm in the graph calculation.",
    )
    clustering_random_seed: int = Field(
        default=0,
        ge=0,
        description="Random seed supplied to spectral-clustering label assignment.",
    )
    clustering_initializations: int = Field(
        default=64,
        gt=0,
        description="K-means initializations used to assign spectral labels.",
    )


class Response40Config(ViperBuildConfig):
    """Configure the historical fit-only 40D response descriptor."""

    spectral_block_count: int = Field(default=8, gt=1)
    spectral_random_seed: int = Field(default=0, ge=0)
    spectral_initializations: int = Field(default=64, gt=0)
    retrieval_topk: int = Field(default=512, gt=0)
    retrieval_temperature: float = Field(default=0.25, gt=0.0)
    standard_deviation_epsilon: float = Field(default=1.0e-6, gt=0.0)
    l2_norm_epsilon: float = Field(default=1.0e-8, gt=0.0)


class ResponseTargetBundleConfig(ViperBuildConfig):
    """Configure the shared response targets and legal hold-shift projection."""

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


class Core83Config(ViperBuildConfig):
    """Configure the control-state plus coefficient-SVD descriptor."""

    kernel: Literal["control_state_coeff_svd_float32_apply_v1"] = (
        "control_state_coeff_svd_float32_apply_v1"
    )
    tail_dimensions: int = Field(default=64, gt=0)
    ridge_penalties: tuple[float, ...] = Field(
        default=(0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0),
        min_length=1,
    )
    svd_backend: Literal["numpy_svd"] = "numpy_svd"
    svd_seed: Literal[0] = 0
    svd_sign_mode: Literal["none"] = "none"
    standard_deviation_floor: float = Field(default=1.0e-6, gt=0.0)
    activity_relative_threshold: float = Field(default=1.0e-6, gt=0.0)
    activity_absolute_threshold: float = Field(default=1.0e-8, gt=0.0)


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


class UnrotatedDescriptorConfig(ViperBuildConfig):
    """Configure the clean 147D rotation-free query space construction."""

    dimensions: int = Field(default=147, ge=147, le=147)
    method: Literal["linear_ridge", "knn_retrieval"] = Field(
        default="knn_retrieval",
        description="Method used to estimate holdout response coordinates.",
    )
    retrieval_pool: Literal["fit_only", "fit_and_tune"] = Field(
        default="fit_and_tune",
        description="Candidate training pool used for KNN response retrieval.",
    )
    knn_k: int = Field(
        default=16,
        ge=1,
        le=1024,
        description="Number of nearest neighbors used in graph prior retrieval.",
    )
    knn_temperature: float = Field(
        default=0.20,
        gt=0.0,
        description="Softmax temperature for nearest neighbor weighting.",
    )
    family64_scale: float = Field(
        default=1.3,
        ge=0.1,
        le=5.0,
        description="Relative feature scale applied to the family64 prior.",
    )
    ridge_penalty: float = Field(
        default=1.0,
        gt=0.0,
        description="L2 regularization penalty for linear ridge estimation.",
    )


class Cluster64DescriptorConfig(ViperBuildConfig):
    """Configure cluster-prob + SVD tail + family64 query space construction."""

    dimensions: int = Field(
        default=192,
        ge=129,
        description="Total descriptor width: cluster_dimensions + 64 SVD columns + 64 family64 columns.",
    )
    cluster_dimensions: int = Field(
        default=64,
        ge=1,
        description="Expected width of the soft cluster probability block.",
    )
    method: Literal["linear_ridge", "knn_retrieval"] = Field(
        default="knn_retrieval",
        description="Method used to estimate holdout response coordinates.",
    )
    retrieval_pool: Literal["fit_only", "fit_and_tune"] = Field(
        default="fit_only",
        description="Candidate training pool used for KNN response retrieval.",
    )
    knn_k: int = Field(
        default=16,
        ge=1,
        le=1024,
        description="Number of nearest neighbors used in graph prior retrieval.",
    )
    knn_temperature: float = Field(
        default=0.20,
        gt=0.0,
        description="Softmax temperature for nearest neighbor weighting.",
    )
    cluster64_scale: float = Field(
        default=1.0,
        ge=0.1,
        le=5.0,
        description="Relative feature scale applied to the cluster assignment probabilities.",
    )
    svd64_scale: float = Field(
        default=1.0,
        ge=0.0,
        le=5.0,
        description="Relative feature scale applied to the 64D SVD tail coordinates.",
    )
    family64_scale: float = Field(
        default=1.3,
        ge=0.1,
        le=5.0,
        description="Relative feature scale applied to the family64 prior.",
    )
    ridge_penalty: float = Field(
        default=1.0,
        gt=0.0,
        description="L2 regularization penalty for linear ridge estimation.",
    )


class PpiSvdDescriptorRefinementConfig(ViperBuildConfig):
    """Configure PPI-only smoothing of the hold response-SVD descriptor block."""

    response_svd_start: int = Field(
        default=64,
        ge=0,
        description="Inclusive start column for the response-SVD descriptor block.",
    )
    response_svd_end: int = Field(
        default=128,
        gt=0,
        description="Exclusive end column for the response-SVD descriptor block.",
    )
    neighbor_count: int = Field(
        default=8,
        gt=0,
        description="Number of PPI nearest neighbors used for each hold gene.",
    )
    alpha: float = Field(
        default=0.28,
        ge=0.0,
        le=1.0,
        description="Convex weight assigned to the PPI neighbor average.",
    )
    ppi_power: float = Field(
        default=0.5,
        gt=0.0,
        description="Exponent applied to nonnegative PPI cosine weights.",
    )
    steps: int = Field(
        default=1,
        gt=0,
        description="Number of smoothing updates applied to hold rows.",
    )
    expected_dimensions: int = Field(
        default=192,
        gt=0,
        description="Expected descriptor width before and after refinement.",
    )
