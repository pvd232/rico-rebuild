"""Types, configurations, and data structures for canonical Hopfield retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from pydantic import Field
from viper.config import (
    BuildConfig,
    DiagnosticConfig,
    EvalConfig,
    TrainConfig,
)
from viper.metrics import Measurement

from rico.domain.response_targets import ResponseTargetBundleMetadata

SPLITS = ("fit", "tune", "hold")
TRAIN_SPLITS = ("fit", "tune")
VARIANT_ID = "mixed_src_snk_ripple_raw_pen1_base_lr2e4"
FAMILY64_SCALE = 1.3
PREDICTION_TOPK = 1600
PREDICTION_TEMPERATURE = 0.055
RESPONSE40_WIDTH = 40
FAMILY64_WIDTH = 64
RESPONSE_COORDINATE_COUNT = 210
RESPONSE_GENE_COUNT = 5000
CANONICAL_SCORING_SURFACE = "global_control_log1p_cp10k_pearson_delta"
CANONICAL_EVALUATOR = "auto"
NUMPY_PEARSON_DELTA_EVALUATOR = "src/rico/eval/metrics.py::pearson_delta"
TORCH_PEARSON_DELTA_EVALUATOR = "src/rico/eval/metrics.py::pearson_delta_torch"
HISTORICAL_SOURCE_COMMIT = "919db054d6b0a87815824a9e1702ad1e710632ff"
HISTORICAL_MODEL_SOURCES = (
    "experiments/v1938_sota_clean_repro/src/step01/hopfield/encoder.py",
    "experiments/v1938_sota_clean_repro/src/step01/hopfield/model.py",
    "experiments/v1938_sota_clean_repro/src/step01/hopfield/train.py",
)


__all__ = (
    "CANONICAL_EVALUATOR",
    "CANONICAL_SCORING_SURFACE",
    "FAMILY64_SCALE",
    "FAMILY64_WIDTH",
    "HISTORICAL_MODEL_SOURCES",
    "HISTORICAL_SOURCE_COMMIT",
    "PREDICTION_TEMPERATURE",
    "PREDICTION_TOPK",
    "RESPONSE40_WIDTH",
    "RESPONSE_COORDINATE_COUNT",
    "RESPONSE_GENE_COUNT",
    "SPLITS",
    "TRAIN_SPLITS",
    "NUMPY_PEARSON_DELTA_EVALUATOR",
    "TORCH_PEARSON_DELTA_EVALUATOR",
    "VARIANT_ID",
    "HopfieldArrays",
    "HopfieldConstructionConfig",
    "HopfieldDiagnosticConfig",
    "HopfieldEvaluationConfig",
    "HopfieldInferenceConfig",
    "HopfieldInputError",
    "HopfieldTrainingConfig",
    "ResponseTargetBundleMetadata",
    "ScoreRecorder",
)


class HopfieldInputError(ValueError):
    """Report an input, axis, or configuration that violates the contract."""


class HopfieldConstructionConfig(BuildConfig):
    """Configure the canonical encoder architecture and initialization."""

    variant_id: Literal["mixed_src_snk_ripple_raw_pen1_base_lr2e4"] = Field(
        default=VARIANT_ID,
        description="Selected Hopfield encoder variant identifier.",
    )
    seed: int = Field(
        default=123_457,
        description="Random seed applied before the encoder parameters are initialized.",
    )
    hidden_dim: int = Field(
        default=384,
        gt=0,
        description="Width of hidden layers in the encoder network.",
    )
    latent_dim: int = Field(
        default=128,
        gt=0,
        description="Width of the normalized retrieval embedding.",
    )
    architecture: Literal["shared_mlp", "block_transformer_qkv"] = Field(
        default="shared_mlp",
        description="Shared MLP retrieval encoder or asymmetric block-transformer Q/K encoder.",
    )
    transformer_token_dim: int = Field(
        default=128,
        gt=0,
        description="Token width used by block-transformer query and key encoders.",
    )
    transformer_heads: int = Field(
        default=4,
        gt=0,
        description="Attention heads per block-transformer layer.",
    )
    transformer_layers: int = Field(
        default=2,
        gt=0,
        description="Transformer layers in each independent query/key tower.",
    )
    value_rank: int = Field(
        default=64,
        gt=0,
        description="Bottleneck width of the residual direct-SVD value adapter.",
    )
    value_residual_scale: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Maximum residual scale applied by the learned coefficient value adapter.",
    )
    family64_scale: float = Field(
        default=FAMILY64_SCALE,
        ge=1.3,
        le=1.3,
        description="Scale applied after fit-and-tune z-scoring of family64 rows.",
    )


class HopfieldTrainingConfig(TrainConfig):
    """Configure the encoder metric-space training and checkpoint-selection."""

    seed: Literal[123457] = Field(
        default=123_457,
        description="Random seed fixed for deterministic training.",
    )
    device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu",
        description="Torch device used for encoder training.",
    )
    epochs: int = Field(
        default=89,
        gt=0,
        description="Number of full-batch encoder updates.",
    )
    patience: int | None = Field(
        default=15,
        description="Number of epochs without tune improvement before early stopping.",
    )
    learning_rate: float = Field(
        default=0.0002,
        ge=0.0002,
        le=0.0002,
        description="AdamW initial learning rate.",
    )
    weight_decay: float = Field(
        default=0.001,
        ge=0.001,
        le=0.001,
        description="AdamW weight decay applied to encoder parameters.",
    )
    similarity_temperature: float = Field(
        default=0.041,
        ge=0.041,
        le=0.041,
        description="Temperature applied to encoder-similarity logits during training.",
    )
    target_temperature: float = Field(
        default=0.043,
        ge=0.043,
        le=0.043,
        description="Temperature applied to coefficient-similarity retrieval targets.",
    )
    target_topk: int = Field(
        default=1920,
        gt=0,
        description="Maximum coefficient neighbors retained in each training target.",
    )
    bank_posterior_weight: float = Field(
        default=0.8,
        ge=0.8,
        le=0.8,
        description="Weight assigned to the denoised coefficient-bank posterior loss.",
    )
    bank_posterior_topk: Literal[1280] = Field(
        default=1280,
        description="Maximum denoised-bank neighbors retained in each posterior target.",
    )
    bank_posterior_temperature: float = Field(
        default=0.03,
        ge=0.03,
        le=0.03,
        description="Temperature applied to denoised coefficient-bank posteriors.",
    )
    bank_rank: Literal[160] = Field(
        default=160,
        description="Centered-PCA rank used to denoise the coefficient memory bank.",
    )
    bank_neighbor_count: Literal[4] = Field(
        default=4,
        description="Nearest coefficient rows blended into each denoised bank row.",
    )
    bank_neighbor_blend: float = Field(
        default=0.5,
        ge=0.5,
        le=0.5,
        description="Fraction of each denoised row replaced by its neighbor average.",
    )
    monitor_interval: Literal[10] = Field(
        default=10,
        description="Epoch interval between retained tune coefficient-correlation scores.",
    )
    train_splits: tuple[Literal["fit", "tune"], ...] = Field(
        default=("fit", "tune"),
        description="Ordered response-bearing splits used for training.",
    )
    prediction_memory_splits: tuple[Literal["fit", "tune"], ...] = Field(
        default=("fit", "tune"),
        description="Ordered memory splits used by checkpoint-selection predictions.",
    )
    monitor_split: Literal["fit", "tune"] = Field(
        default="tune",
        description="Response-bearing split used to select the accepted checkpoint.",
    )
    monitor_metric: Literal["coeff_rowcorr"] = Field(
        default="coeff_rowcorr",
        description="Tune statistic recorded during training.",
    )
    checkpoint_selection: Literal["final", "monitor_max"] = Field(
        default="final",
        description=(
            "Whether the accepted encoder is the fixed final epoch or the "
            "maximum monitored coefficient-correlation checkpoint."
        ),
    )
    prediction_topk: int = Field(
        default=1920,
        gt=0,
        description="Maximum fit-and-tune neighbors used by monitor predictions.",
    )
    early_stop_patience: Literal[0] = Field(
        default=0,
        description="Zero disables early stopping in the baseline 89-epoch run.",
    )
    gene_value_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Weight assigned to raw gene-space reconstruction loss.",
    )
    gene_value_temperature: float = Field(
        default=0.055,
        gt=0.0,
        description="Temperature applied to raw gene-space similarities.",
    )
    gene_pearson_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Weight assigned to differentiable Pearson delta gene loss.",
    )
    gene_value_basis_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Training-time blend from raw retrieved values to decoded learned direct-SVD values.",
    )


class HopfieldInferenceConfig(BuildConfig):
    """Configure continuous Hopfield associative retrieval and dual-space decoding."""

    device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu",
        description="Torch device used for checkpoint-only inference.",
    )
    memory_split: Literal["fit"] = Field(
        default="fit",
        description="Only split whose matched response rows form retrieval values.",
    )
    temperature: float = Field(
        default=PREDICTION_TEMPERATURE,
        gt=0.0,
        description="Base softmax temperature used for retrieval attention.",
    )
    topk: int = Field(
        default=PREDICTION_TOPK,
        gt=0,
        description="Maximum nearest neighbors retained during attention retrieval.",
    )
    iterative_steps: int = Field(
        default=1,
        ge=1,
        description="Number of continuous Hopfield query relaxation steps.",
    )
    step_blend: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Momentum blend between query and retrieved state in multi-step updates.",
    )
    adaptive_uncertainty_enabled: bool = Field(
        default=False,
        description="Whether to use query-specific adaptive uncertainty temperature scaling.",
    )
    adaptive_tau_min: float = Field(
        default=0.052,
        gt=0.0,
        description="Base sharp temperature applied to high-confidence interior queries.",
    )
    adaptive_tau_max: float = Field(
        default=0.30,
        gt=0.0,
        description="Regularized maximum temperature applied to out-of-distribution queries.",
    )
    adaptive_theta: float = Field(
        default=0.70,
        description="Cosine similarity midpoint for the sigmoidal temperature transition.",
    )
    adaptive_kappa: float = Field(
        default=25.0,
        gt=0.0,
        description="Steepness of the sigmoidal adaptive uncertainty temperature transition.",
    )
    prior_fusion_enabled: bool = Field(
        default=False,
        description="Whether to blend retrieved predictions with closed-form prior ridge on OOD tail.",
    )
    prior_feature_start: int | None = Field(
        default=None,
        ge=0,
        description="Optional inclusive descriptor-column start for the prior ridge block.",
    )
    prior_feature_end: int | None = Field(
        default=None,
        gt=0,
        description="Optional exclusive descriptor-column end for the prior ridge block.",
    )
    prior_prediction_space: Literal["gene", "coefficient"] = Field(
        default="gene",
        description="Whether prior ridge predicts gene deltas directly or response coefficients decoded to genes.",
    )
    prior_ridge_lambda: float = Field(
        default=50000.0,
        gt=0.0,
        description="L2 ridge penalty for the closed-form prior predictor.",
    )
    prior_blend_thresh: float = Field(
        default=0.50,
        description="Cosine similarity threshold below which prior blending activates.",
    )
    prior_blend_weight: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="Maximum blend weight assigned to prior predictions on extreme OOD tail.",
    )
    dual_space_enabled: bool = Field(
        default=False,
        description="Whether to blend raw Hopfield predictions with 210D latent response basis reconstruction.",
    )
    dual_space_base_weight: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Base convex weight assigned to the 210D orthogonal basis reconstruction.",
    )
    dual_space_ood_weight: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        description="Additional convex weight assigned to 210D basis for out-of-distribution queries.",
    )
    dual_space_thresh: float = Field(
        default=0.50,
        description="Similarity threshold midpoint for the sigmoidal dual-space basis transition.",
    )
    residual_correction_enabled: bool = Field(
        default=False,
        description="Whether to apply continuous Hopfield training residual field correction.",
    )
    residual_correction_mode: Literal["attention_residual", "full_composite_loo"] = (
        Field(
            default="attention_residual",
            description="Residual target used by the linear residual field correction.",
        )
    )
    residual_ridge_lambda: float = Field(
        default=15000.0,
        gt=0.0,
        description="L2 ridge penalty for the continuous residual field solver.",
    )
    residual_weight: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Multiplier applied to the estimated residual field correction.",
    )
    snr_weighting_enabled: bool = Field(
        default=False,
        description="Whether to apply soft-threshold signal-to-noise ratio gene variance weighting.",
    )
    snr_alpha: float = Field(
        default=0.35,
        ge=0.0,
        description="Regularization multiplier relative to median gene variance.",
    )
    snr_power: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        description="Sub-linear power exponent for gene variance shrinkage.",
    )


class HopfieldDiagnosticConfig(DiagnosticConfig):
    """Select prediction diagnostics emitted after inference."""

    expected_splits: tuple[Literal["fit", "tune", "hold"], ...] = Field(
        default=SPLITS,
        description="Ordered splits that diagnostics must observe without refitting.",
    )


class HopfieldEvaluationConfig(EvalConfig):
    """Bind evaluation to the canonical global-control PearsonDelta surface."""

    scoring_surface: Literal["global_control_log1p_cp10k_pearson_delta"] = Field(
        default=CANONICAL_SCORING_SURFACE,
        description="Named response surface supplied to the evaluation stage.",
    )
    evaluator: Literal[
        "auto",
        "src/rico/eval/metrics.py::pearson_delta",
        "src/rico/eval/metrics.py::pearson_delta_torch",
        "src/mantra/eval/eval.py::pearson_delta",
    ] = Field(
        default=CANONICAL_EVALUATOR,
        description="Canonical function used to score every compared prediction.",
    )


@dataclass(frozen=True, slots=True)
class HopfieldArrays:
    """Hold split arrays consumed by Hopfield training and inference."""

    feature: dict[str, np.ndarray]
    coefficient: dict[str, np.ndarray]
    matched_delta: dict[str, np.ndarray]
    gene_shift: dict[str, np.ndarray]
    perturbations: dict[str, np.ndarray]
    genes: np.ndarray
    response_decoder: np.ndarray
    bundle_digest: str
    response_target_bundle_id: str
    source_digests: dict[str, str]

    @property
    def feature_dim(self) -> int:
        """Return the encoder input width shared by all splits."""
        return int(self.feature["fit"].shape[1])


class ScoreRecorder(Protocol):
    """Describe the bound VIPER metric recorder used during training."""

    def __call__(
        self, value: float, *, epoch: int | None = None, step: int | None = None
    ) -> Measurement:
        """Record one scalar at an optional epoch and step."""
        ...
