"""Typed configuration for MIL training and evaluation stages."""

from typing import Literal
from viper.config import TrainConfig, EvalConfig


class SharedProgramTrainConfig(TrainConfig):
    seed: int = 123460
    predictor_passes: int = 32
    teacher_initial_epochs: int = 25
    program_rank: int = 32
    propagation_depth: Literal[0, 12] = 0
    initialization: Literal["response_only"] = "response_only"
    program_fields: Literal[1, 8, 33] = 1
    process_fallback: Literal["pooled", "evidence_shared"] = "pooled"
    loading_conditioner: Literal["off", "zero", "real", "shuffled"] = "off"
    ag_context: Literal["bounded", "affine", "off"] = "bounded"
    program_enabled: bool = True
    heterograph_enabled: bool = True
    identity_encoder: Literal[
        "prepared_family64", "biological", "biological_shuffled"
    ] = "prepared_family64"
    corum_annotation: Literal["off", "real"] = "off"
    graph_annotation: Literal["off", "go", "gene_family"] = "off"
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
