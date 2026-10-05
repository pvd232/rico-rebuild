"""Typed configuration for MIL training and evaluation stages."""

from __future__ import annotations

from typing import Literal

from viper.config import EvalConfig, TrainConfig


class MILTrainConfig(TrainConfig):
    seed: int = 123460
    predictor_passes: int = 32
    teacher_initial_epochs: int = 25
    program_rank: int = 32
    propagation_depth: Literal[0] = 0
    initialization: Literal["response_only"] = "response_only"
    program_fields: Literal[1] = 1
    process_fallback: Literal["pooled"] = "pooled"
    loading_conditioner: Literal["off"] = "off"
    ag_context: Literal["affine"] = "affine"
    program_enabled: Literal[True] = True
    heterograph_enabled: Literal[True] = True
    identity_encoder: Literal["prepared_family64"] = "prepared_family64"
    corum_annotation: Literal["off"] = "off"
    graph_annotation: Literal["off"] = "off"
    minimum_passes: int = 0
    plateau_patience: int = 3
    negative_margin: float = 0.003
    reference_curve: tuple[float, ...] = ()
    selection_metric: Literal["pearson_delta"] = "pearson_delta"
    selection_split: Literal["tune"] = "tune"


class ResponseEvalConfig(EvalConfig):
    split: Literal["tune", "hold"] = "hold"


class CellTeacherConfig(TrainConfig):
    """Initial teacher identity is independent of downstream predictor settings."""

    seed: int = 123464
    epochs: Literal[25] = 25
