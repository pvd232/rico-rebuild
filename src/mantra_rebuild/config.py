"""Define workspace-owned stage config types."""

from pydantic import Field
from viper.config import (
    BuildConfig as ViperBuildConfig,
    DiagnosticConfig as ViperDiagnosticConfig,
    EmbedConfig as ViperEmbedConfig,
    EvalConfig as ViperEvalConfig,
    TrainConfig as ViperTrainConfig,
)


class BuildConfig(ViperBuildConfig):
    """Select the delimiter consumed by the prior builder."""

    delimiter: str = ","


class EmbedConfig(ViperEmbedConfig):
    """Select the dimension of the example embedding."""

    dimensions: int = Field(default=2, gt=0)


class TrainConfig(ViperTrainConfig):
    """Select the number of example training passes."""

    epochs: int = Field(default=1, gt=0)


class EvalConfig(ViperEvalConfig):
    """Select the label written beside the example predictions."""

    label: str = "baseline"


class DiagnosticConfig(ViperDiagnosticConfig):
    """Configure the example terminal diagnostic report."""

    include_summary: bool = True
