"""Typed configuration for MIL training and evaluation stages."""

from __future__ import annotations

from typing import Literal, Self

import torch
from pydantic import ConfigDict, Field, PositiveInt, field_validator, model_validator
from viper.config import EvalConfig, TrainConfig

from rico.domain.mil.config import (
    IdentityEncoder,
    KeySource,
    ModelConfig,
    ProcessRepresentation,
    ProcessRouting,
    ResponseProxy,
)
from rico.domain.mil.settings import (
    PredictorLoss,
    PredictorUpdates,
    TeacherUpdates,
    TuneThresholds,
)


def stage_seed(seed: int, replicate_seeds: tuple[int, ...]) -> int:
    """Use the seed VIPER installed before this torch stage, before any reseeding."""
    if not replicate_seeds:
        return seed
    actual = torch.initial_seed()
    if actual not in replicate_seeds:
        raise ValueError("Unexpected VIPER replicate seed")
    return actual


class MILTrainConfig(TrainConfig):
    """Budgets, architecture and validation rule for the alternating MIL fit."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    seed: int = Field(
        default=123464,
        ge=0,
        le=2**32 - 24,
        description="Seed shared by the teacher and predictor.",
    )
    replicate_seeds: tuple[int, ...] = Field(default=(), exclude_if=lambda v: not v)
    key_source: KeySource = Field(
        default="alternating", exclude_if=lambda v: v == "alternating"
    )
    predictor_passes: int = Field(
        default=32, gt=0, description="Maximum passes over FIT perturbations."
    )
    teacher_initial_epochs: Literal[25] = Field(
        default=25, description="Epochs required by the saved cell teacher."
    )
    program_rank: Literal[32] = Field(
        default=32, description="Number of process activities in the supported decoder."
    )
    proxy: ResponseProxy = Field(
        default_factory=ResponseProxy,
        description="FIT neighbors used to estimate missing responses in the regulatory graph.",
    )
    propagation_depth: Literal[0, 1, 2] = 0
    propagation_alpha: float = Field(default=0.5, ge=0, le=1)
    process_representation: ProcessRepresentation = "grouped"
    initialization: Literal["response_only"] = "response_only"
    program_fields: Literal[1, 6] = 1
    program_routing: ProcessRouting = "fixed"
    process_fallback: Literal["pooled"] = "pooled"
    loading_conditioner: Literal["off"] = "off"
    ag_context: Literal["affine"] = "affine"
    program_enabled: bool = Field(
        default=True,
        description="Fixed P7 may lock process gain to zero for a matched control.",
    )
    heterograph_enabled: Literal[True] = True
    identity_encoder: IdentityEncoder = "prepared_family"
    corum_annotation: Literal["off"] = "off"
    graph_annotation: Literal["off"] = "off"
    minimum_passes: int = Field(
        default=0, ge=0, description="Passes required before TUNE can stop training."
    )
    plateau_patience: int = Field(
        default=3, gt=0, description="Consecutive passes evaluated for a TUNE plateau."
    )
    negative_margin: float = Field(
        default=0.003,
        ge=0,
        description="TUNE Pearson deficit relative to a reference pass.",
    )
    reference_curve: tuple[float, ...] = ()
    predictor: PredictorUpdates = PredictorUpdates()
    teacher: TeacherUpdates = TeacherUpdates()
    teacher_refresh_epochs: PositiveInt = 1
    loss: PredictorLoss = PredictorLoss()
    thresholds: TuneThresholds = TuneThresholds()
    selection_metric: Literal["pearson_delta"] = "pearson_delta"
    selection_split: Literal["tune"] = "tune"

    @field_validator("identity_encoder", mode="before")
    @classmethod
    def read_published_encoder(cls, name: object) -> object:
        """Preserve the meaning of the encoder in the published training recipe."""
        return "prepared_family" if name == "prepared_family64" else name

    @model_validator(mode="after")
    def check_budget(self) -> Self:
        """The earliest stopping point must fit within the predictor budget."""
        ModelConfig(
            program_fields=self.program_fields,
            program_routing=self.program_routing,
            process_representation=self.process_representation,
            propagation_alpha=self.propagation_alpha,
            identity_encoder=self.identity_encoder,
            program_enabled=self.program_enabled,
        ).validate(self.program_rank, self.propagation_depth)
        if self.key_source == "direct" and (
            self.identity_encoder != "learned_g"
            or self.loss.alignment
            or self.loss.metric_regularization
            or self.loss.region_alignment
        ):
            raise ValueError(
                "Direct prediction requires learned G without donor or key losses"
            )
        if self.minimum_passes > self.predictor_passes:
            raise ValueError("minimum_passes exceeds predictor_passes")
        return self


class ResponseEvalConfig(EvalConfig):
    split: Literal["tune", "hold"] = "hold"
    device: Literal["cpu", "cuda"] = "cuda"


class CellTeacherConfig(TrainConfig):
    """Initial teacher identity is independent of downstream predictor settings."""

    seed: int = 123464
    replicate_seeds: tuple[int, ...] = Field(default=(), exclude_if=lambda v: not v)
    epochs: Literal[25] = 25
    teacher: TeacherUpdates = TeacherUpdates()
    identity_encoder: IdentityEncoder = "prepared_family"
