"""Declared configuration for the adopted Hopfield recipe."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from viper.config import BuildConfig, EvalConfig, TrainConfig


class HopfieldTrainConfig(TrainConfig):
    seed: int = 123457
    epochs: int = Field(default=180, ge=1)
    hidden_dim: int = 384
    latent_dim: int = 128
    learning_rate: float = 0.0002
    weight_decay: float = 0.001
    training_temperature: float = 0.075


class HopfieldEvalConfig(EvalConfig):
    split: Literal["tune", "hold"] = "hold"


class HopfieldCalibrationConfig(BuildConfig):
    hidden_dim: int = 384
    latent_dim: int = 128
    training_temperature: float = 0.075
