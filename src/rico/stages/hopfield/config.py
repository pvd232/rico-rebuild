"""Declared configuration for the adopted Hopfield recipe."""

from typing import Literal
from pydantic import Field
from viper.config import BuildConfig, TrainConfig, EvalConfig, EmbedConfig


class HopfieldInputsConfig(BuildConfig):
    preset: Literal["expanded", "original"] = "expanded"


class HopfieldTrainConfig(TrainConfig):
    seed: int = 123457
    epochs: int = Field(default=180, ge=1)
    hidden_dim: int = 384
    latent_dim: int = 128
    learning_rate: float = 0.0002
    weight_decay: float = 0.001
    training_temperature: float = 0.065


class HopfieldEvalConfig(EvalConfig):
    split: Literal["tune", "hold"] = "hold"


class HopfieldCalibrationConfig(BuildConfig):
    hidden_dim: int = 384
    latent_dim: int = 128
    training_temperature: float = 0.065


class HopfieldFamilyConfig(EmbedConfig):
    ridge_scale: float = Field(default=100000.0, gt=0)
    output_multiplier: float = Field(default=1.4, gt=0)
