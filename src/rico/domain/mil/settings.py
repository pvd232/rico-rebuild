"""Scientific choices for alternating MIL teacher and predictor updates."""

from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

TEMPERATURE_MULTIPLIER = 0.975


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class PredictorUpdates(Settings):
    """AdamW rates are multiples of the backbone rate. Adam updates gain once per pass.

    Noise affects only the Family features. Its scale is measured in standard
    deviations across FIT genes. The temperature multiplier sharpens retrieval
    for gene predictions while coefficient loss uses the learned temperature.
    """

    learning_rate: PositiveFloat = 0.001
    weight_decay: NonNegativeFloat = 0.0001
    matrix_multiplier: PositiveFloat = 0.3
    temperature_multiplier: PositiveFloat = 0.1
    interaction_multiplier: PositiveFloat = 30.0
    gain_rate: PositiveFloat = 0.05
    batch_size: PositiveInt = 128
    gradient_clip: PositiveFloat = 5.0
    family_noise: NonNegativeFloat = 0.6
    gene_temperature_multiplier: PositiveFloat = TEMPERATURE_MULTIPLIER
    constant_passes: NonNegativeInt = 8
    final_rate_fraction: float = Field(default=0.1, gt=0, le=1)


class TuneThresholds(Settings):
    """Minimum Pearson improvements for early stopping and the reference comparison."""

    reference_window: PositiveInt = 4
    reference_improvement: NonNegativeFloat = 0.0002
    plateau_improvement: NonNegativeFloat = 0.0001


class PredictorLoss(Settings):
    """Weights for the five predictor losses and ridge used to reconstruct FIT profiles."""

    coefficient: NonNegativeFloat = 0.1
    metric_regularization: NonNegativeFloat = 0.1
    alignment: NonNegativeFloat = 1.0
    reconstruction: NonNegativeFloat = 0.1
    gene_correlation: NonNegativeFloat = 0.2
    reconstruction_ridge: PositiveFloat = 0.01
    region_alignment: NonNegativeFloat = Field(
        default=0.0, exclude_if=lambda v: v == 0.0
    )
    masked_proxy_reliability: bool = Field(
        default=False,
        exclude_if=lambda v: not v,
        description="Weight only masked-proxy query errors by existing normalized FIT reliability.",
    )

    @model_validator(mode="after")
    def require_predictor_signal(self) -> Self:
        """Ridge conditions the reconstruction solve and supplies no loss on its own."""
        if not any(
            (
                self.coefficient,
                self.metric_regularization,
                self.alignment,
                self.reconstruction,
                self.gene_correlation,
            )
        ):
            raise ValueError("At least one MIL predictor loss weight must be positive")
        return self


class TeacherUpdates(Settings):
    """Fit cell attention on sampled FIT cells and compute retrieval keys from all cells.

    The anchor pulls keys toward the response coordinates. Its weight falls
    linearly from one to the final fraction between the two specified epochs.
    """

    learning_rate: PositiveFloat = 0.001
    weight_decay: NonNegativeFloat = 0.0001
    batch_size: PositiveInt = 128
    gradient_clip: PositiveFloat = 5.0
    objective: Literal["full", "no_direct", "no_retrieval"] = Field(
        default="full", exclude_if=lambda v: v == "full"
    )
    sampling: Literal["all", "farthest"] = "farthest"
    retrieval_temperature: PositiveFloat = 0.1
    retrieval_correlation: NonNegativeFloat = 0.2
    direct_correlation: NonNegativeFloat = 0.2
    fade_start: NonNegativeInt = 5
    fade_end: PositiveInt = 15
    final_anchor_weight: float = Field(default=0.1, ge=0, le=1)

    @model_validator(mode="after")
    def check_fade(self) -> Self:
        if self.fade_end <= self.fade_start:
            raise ValueError("The teacher anchor fade must end after it starts")
        return self
