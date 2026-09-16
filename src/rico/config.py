"""Define validated settings consumed by MANTRA's VIPER stages."""

from pydantic import Field
from viper.config import (
    BuildConfig as ViperBuildConfig,
    DiagnosticConfig as ViperDiagnosticConfig,
    EmbedConfig as ViperEmbedConfig,
    EvalConfig as ViperEvalConfig,
    HttpConfig as ViperHttpConfig,
    TrainConfig as ViperTrainConfig,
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
            "cell_barcode",
            "gene",
            "gene_id",
            "gene_transcript",
            "sgID_AB",
            "mitopercent",
        ),
        description="Ordered cell annotations retained in the canonical slim H5AD.",
    )
    var_fields: tuple[str, ...] = Field(
        default=("gene_id", "gene_name"),
        description="Ordered gene identifiers retained in the canonical slim H5AD.",
    )


class RawAtlasInspectionConfig(ViperBuildConfig):
    """Configure the metadata-only inspection of a downloaded atlas."""


class BuildConfig(ViperBuildConfig):
    """Select the delimiter consumed by the prior builder."""

    delimiter: str = Field(
        default=",",
        description="Column delimiter consumed by the example prior builder.",
    )


class EmbedConfig(ViperEmbedConfig):
    """Select the dimension of the example embedding."""

    dimensions: int = Field(
        default=2,
        gt=0,
        description="Number of columns written by the example embedding stage.",
    )


class TrainConfig(ViperTrainConfig):
    """Select the number of example training passes."""

    epochs: int = Field(
        default=1,
        gt=0,
        description="Number of passes performed by the example training stage.",
    )


class EvalConfig(ViperEvalConfig):
    """Select the label written beside the example predictions."""

    label: str = Field(
        default="baseline",
        description="Label attached to the example evaluation output.",
    )


class DiagnosticConfig(ViperDiagnosticConfig):
    """Configure the example terminal diagnostic report."""

    include_summary: bool = Field(
        default=True,
        description="Whether the example diagnostic includes its summary section.",
    )
