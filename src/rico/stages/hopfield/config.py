"""Declared configuration for the adopted Hopfield recipe."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import ConfigDict, Field, PositiveInt, field_validator, model_validator
from viper.config import BuildConfig, EmbedConfig, EvalConfig, TrainConfig

# VIPER validates this module in isolation from the training implementation.
Objective = Literal["fixed", "calibrated", "kl_only", "equal_gradient", "mse_only"]


class KeyGeometryConfig(EmbedConfig):
    """Response coordinates used as FIT keys for the shared encoder."""

    representation: Literal[
        "decoded_white", "decoded_rms", "coefficient_white", "coefficient_rms"
    ] = "decoded_white"
    dimensions: int = Field(default=64, ge=1)
    scale: float = Field(default=0.2, gt=0, allow_inf_nan=False)


class ResponseTeacherConfig(EmbedConfig):
    """Match entropy at the coordinate temperature, then soften the decoded distribution."""

    reference_temperature: float = Field(default=0.043, gt=0, allow_inf_nan=False)
    decoded_multiplier: float = Field(default=1.4, gt=0, allow_inf_nan=False)


class HopfieldTrainConfig(TrainConfig):
    """Fit one encoder seed. Replicates share a reference initialization for loss scaling."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    keys: KeyGeometryConfig = Field(
        default_factory=KeyGeometryConfig,
        description="Projection fitted to the measured FIT perturbation responses.",
    )
    teacher: ResponseTeacherConfig = Field(
        default_factory=ResponseTeacherConfig,
        description="FIT response similarities that supervise the shared encoder.",
    )
    gradient_clip: float = Field(
        default=5.0, gt=0, description="Maximum gradient norm before the AdamW update."
    )
    candidate_counts: tuple[PositiveInt, ...] | None = Field(
        default=None,
        min_length=1,
        description="Ordered neighbor counts to evaluate in place of the named grid.",
    )
    temperature_rules: tuple[tuple[str, dict[str, float]], ...] | None = Field(
        default=None,
        min_length=1,
        description="Ordered temperature rules for TUNE. The first exact tie wins.",
    )

    @field_validator("temperature_rules")
    @classmethod
    def check_temperatures(
        cls, rules: tuple[tuple[str, dict[str, float]], ...] | None
    ) -> tuple[tuple[str, dict[str, float]], ...] | None:
        """A policy uses a positive fixed temperature or a bounded sigmoid."""
        if rules is None:
            return None
        if len(dict(rules)) != len(rules):
            raise ValueError("Temperature names must be unique")
        for name, rule in rules:
            if set(rule) == {"fixed"} and rule["fixed"] > 0:
                continue
            if (
                set(rule) == {"minimum", "maximum", "midpoint", "slope"}
                and 0 < rule["minimum"] <= rule["maximum"]
                and rule["slope"] > 0
            ):
                continue
            raise ValueError(f"Invalid retrieval temperature rule {name}")
        return rules

    tune_interval: int = Field(
        default=10, ge=1, description="Evaluate after one update and every N updates."
    )
    calibration_seed: int = Field(default=123457, ge=0, le=2**32 - 1)
    mse_gradient_ratio: float = Field(
        default=0.1,
        gt=0,
        description="Target ratio of weighted MSE to KL gradient norms at the reference initialization.",
    )
    objective: Objective = Field(
        default="calibrated",
        description="FIT loss used by both AdamW and the VIPER objective measurement.",
    )
    fixed_mse_weight: float | None = Field(
        default=None,
        gt=0,
        description="Coefficient of matched expression MSE when holding KL at one across control comparisons.",
    )

    @model_validator(mode="after")
    def check_fixed_weight(self) -> Self:
        """Require the coefficient only for a fixed loss so overrides cannot go unused."""
        if (self.objective == "fixed") != (self.fixed_mse_weight is not None):
            raise ValueError("Use fixed_mse_weight and the fixed objective together")
        return self

    donor_grid: Literal["standard", "restricted"] = Field(
        default="standard",
        description="Candidate donor counts for TUNE selection. FIT always uses every non-self donor.",
    )
    seed: int = Field(default=123457, ge=0, le=2**32 - 1)
    epochs: int = Field(default=180, ge=1)
    hidden_dim: int = Field(default=384, gt=0)
    latent_dim: int = Field(default=128, gt=0)
    learning_rate: float = Field(default=0.0002, gt=0)
    weight_decay: float = Field(default=0.001, ge=0)
    training_temperature: float = Field(default=0.075, gt=0, le=2)


class HopfieldEvalConfig(EvalConfig):
    split: Literal["tune", "hold"] = "hold"


class HopfieldCalibrationConfig(BuildConfig):
    """Only settings that determine FIT gradients and their relative weighting."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    calibration_seed: int = Field(default=123457, ge=0, le=2**32 - 1)
    mse_gradient_ratio: float = Field(default=0.1, gt=0)
    hidden_dim: int = Field(default=384, gt=0)
    latent_dim: int = Field(default=128, gt=0)
    training_temperature: float = Field(default=0.075, gt=0, le=2)

    @classmethod
    def from_training(cls, config: HopfieldTrainConfig) -> Self:
        """Exclude the training seed, optimizer and TUNE choices from calibration."""
        return cls.model_validate(config.model_dump(include=set(cls.model_fields)))
