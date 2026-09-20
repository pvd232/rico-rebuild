"""Reproduce the selected v1938 Hopfield encoder from explicit array artifacts."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import torch
import torch.nn.functional as functional
from pydantic import Field
from torch import nn
from torch.optim.optimizer import StateDict
from viper.config import (
    BuildConfig,
    DiagnosticConfig,
    TrainConfig,
)
from viper.metrics import Measurement

from rico.cuda_capacity import (
    HOPFIELD_RESERVE_BYTES,
    CudaCapacityCheck,
    require_cuda_capacity,
)
from rico.domain.response_targets import ResponseTargetBundleMetadata
from rico.hashing import (
    ordered_strings_sha256,
    sha256_bytes,
    sha256_file,
    typed_array_sha256,
)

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
CANONICAL_EVALUATOR = "src/rico/eval/metrics.py::pearson_delta"
HISTORICAL_SOURCE_COMMIT = "919db054d6b0a87815824a9e1702ad1e710632ff"
HISTORICAL_MODEL_SOURCES = (
    "experiments/v1938_sota_clean_repro/src/step01/hopfield/encoder.py",
    "experiments/v1938_sota_clean_repro/src/step01/hopfield/model.py",
    "experiments/v1938_sota_clean_repro/src/step01/hopfield/train.py",
    "experiments/v1938_sota_clean_repro/runs/"
    "matrix_fit_only_bold_step02_20260715T083000Z/scripts/"
    "run_raw_gene_readout_tuning.py",
)


class HopfieldInputError(ValueError):
    """Report an input, axis, or configuration that violates the replay contract."""


class HopfieldConstructionConfig(BuildConfig):
    """Fix the selected v1938 encoder architecture and initialization."""

    variant_id: Literal["mixed_src_snk_ripple_raw_pen1_base_lr2e4"] = Field(
        default=VARIANT_ID,
        description="Selected v1938 Hopfield encoder variant reproduced by this graph.",
    )
    seed: int = Field(
        default=123_457,
        description="Random seed applied before the encoder parameters are initialized.",
    )
    hidden_dim: int = Field(
        default=384,
        gt=0,
        description="Width of both hidden layers in the historical encoder.",
    )
    latent_dim: int = Field(
        default=128,
        gt=0,
        description="Width of the normalized retrieval embedding.",
    )
    family64_scale: float = Field(
        default=FAMILY64_SCALE,
        ge=1.3,
        le=1.3,
        description="Scale applied after fit-and-tune z-scoring of family64 rows.",
    )


class HopfieldTrainingConfig(TrainConfig):
    """Fix the selected v1938 training and checkpoint-selection calculation."""

    seed: Literal[123457] = Field(
        default=123_457,
        description="Random seed fixed by the selected historical training run.",
    )
    device: Literal["cpu", "cuda"] = Field(
        default="cpu",
        description="Torch device used for the bounded encoder training run.",
    )
    epochs: int = Field(
        default=89,
        gt=0,
        description="Number of full-batch encoder updates in the selected run.",
    )
    patience: int | None = Field(
        default=15,
        description="Number of epochs without tune improvement before early stopping.",
    )
    learning_rate: float = Field(
        default=0.0002,
        ge=0.0002,
        le=0.0002,
        description="AdamW learning rate selected by the retained replay.",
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
    target_topk: Literal[1920] = Field(
        default=1920,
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
        description="Whitened-PCA rank used to denoise the coefficient memory bank.",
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
    train_splits: tuple[Literal["fit"], Literal["tune"]] = Field(
        default=("fit", "tune"),
        description="Ordered response-bearing splits used by the historical trainer.",
    )
    prediction_memory_splits: tuple[Literal["fit"], Literal["tune"]] = Field(
        default=("fit", "tune"),
        description="Ordered memory splits used by checkpoint-selection predictions.",
    )
    monitor_split: Literal["tune"] = Field(
        default="tune",
        description="Response-bearing split used to select the accepted checkpoint.",
    )
    monitor_metric: Literal["coeff_rowcorr"] = Field(
        default="coeff_rowcorr",
        description="Historical tune statistic used to rank scored checkpoints.",
    )
    prediction_topk: Literal[1920] = Field(
        default=1920,
        description="Maximum fit-and-tune neighbors used by monitor predictions.",
    )
    early_stop_patience: Literal[0] = Field(
        default=0,
        description="Zero disables early stopping in the selected 89-epoch replay.",
    )
    gene_value_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=0.0,
        description="Disabled gene-space training branch in the selected variant.",
    )
    family_bonus: float = Field(
        default=0.0,
        ge=0.0,
        le=0.0,
        description="Disabled family-similarity utility bonus in the selected variant.",
    )
    mode_identity_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=0.0,
        description="Disabled response-derived mode-identity utility in the selected variant.",
    )
    geometry_block_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=0.0,
        description="Disabled response-block loss in the selected variant.",
    )
    geometry_slot_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=0.0,
        description="Disabled effective-slot loss in the selected variant.",
    )
    geometry_coefficient_route_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=0.0,
        description="Disabled coefficient-route loss in the selected variant.",
    )
    geometry_coefficient_route_scale: float = Field(
        default=12.0,
        ge=12.0,
        le=12.0,
        description="Inactive signed-channel scale retained from the historical config.",
    )
    geometry_slot_minimum_effective_count: float = Field(
        default=0.0,
        ge=0.0,
        le=0.0,
        description="Inactive lower effective-support boundary in the selected variant.",
    )
    geometry_slot_maximum_effective_count: float = Field(
        default=0.0,
        ge=0.0,
        le=0.0,
        description="Inactive upper effective-support boundary in the selected variant.",
    )
    bank_svd_backend: Literal["numpy_svd"] = Field(
        default="numpy_svd",
        description="Historical deterministic decomposition backend for the bank.",
    )
    bank_svd_seed: Literal[0] = Field(
        default=0,
        description="Historical decomposition seed recorded even though NumPy SVD is exact.",
    )
    bank_svd_sign_mode: Literal["vt_max_abs_positive"] = Field(
        default="vt_max_abs_positive",
        description="Sign convention applied to every retained right singular vector.",
    )
    training_value_memory: Literal["coeff"] = Field(
        default="coeff",
        description="Unmodified coefficient rows used as training retrieval values.",
    )
    prediction_value_memory: Literal["coeff"] = Field(
        default="coeff",
        description="Unmodified coefficient rows used by monitor predictions.",
    )


class HopfieldInferenceConfig(BuildConfig):
    """Fix the historical fit-only raw-gene retrieval calculation."""

    device: Literal["cpu", "cuda"] = Field(
        default="cpu",
        description="Torch device used for checkpoint-only inference.",
    )
    memory_split: Literal["fit"] = Field(
        default="fit",
        description="Only split whose matched response rows form retrieval values.",
    )
    topk: int = Field(
        default=PREDICTION_TOPK,
        gt=0,
        description="Maximum fit-memory rows retained for each prediction.",
    )
    temperature: float = Field(
        default=PREDICTION_TEMPERATURE,
        gt=0.0,
        description="Softmax temperature applied to fit-memory similarities.",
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
    prior_ridge_lambda: float = Field(
        default=50000.0,
        gt=0.0,
        description="L2 ridge penalty for the closed-form prior gene-space predictor.",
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
    """Select the immutable prediction diagnostics emitted after inference."""

    expected_splits: tuple[Literal["fit", "tune", "hold"], ...] = Field(
        default=SPLITS,
        description="Ordered splits that diagnostics must observe without refitting.",
    )


class HopfieldEvaluationConfig(DiagnosticConfig):
    """Bind the replay to the canonical global-control PearsonDelta surface."""

    scoring_surface: Literal["global_control_log1p_cp10k_pearson_delta"] = Field(
        default=CANONICAL_SCORING_SURFACE,
        description="Named response surface supplied only to the evaluation stage.",
    )
    evaluator: Literal[
        "src/rico/eval/metrics.py::pearson_delta",
        "src/mantra/eval/eval.py::pearson_delta",
    ] = Field(
        default=CANONICAL_EVALUATOR,
        description="Canonical function used to score every compared prediction.",
    )


@dataclass(frozen=True, slots=True)
class HopfieldArrays:
    """Hold the exact split arrays consumed by v1938 training and inference."""

    feature: dict[str, np.ndarray]
    coefficient: dict[str, np.ndarray]
    matched_delta: dict[str, np.ndarray]
    gene_shift: dict[str, np.ndarray]
    perturbations: dict[str, np.ndarray]
    genes: np.ndarray
    response_decoder: np.ndarray
    response_rotation: np.ndarray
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


class HopfieldEncoder(nn.Module):
    """Map one explicit perturbation feature row to a normalized latent key."""

    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int) -> None:
        """Construct the retained two-hidden-layer v1938 encoder."""

        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Return one L2-normalized retrieval key per input row."""

        return functional.normalize(self.net(value), dim=1)


def configure_reproducible_torch(seed: int, device: torch.device) -> None:
    """Apply the deterministic v1938 seed and kernel policy."""

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(variable, "1")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise HopfieldInputError("CUDA training requested but CUDA is unavailable")


def resolve_device(name: str) -> torch.device:
    """Resolve a declared CPU or CUDA device without an implicit fallback."""

    if name not in {"cpu", "cuda"}:
        raise HopfieldInputError(f"unsupported Hopfield device: {name}")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise HopfieldInputError("CUDA replay requested but CUDA is unavailable")
    return device


def centered_l2(value: torch.Tensor) -> torch.Tensor:
    """Return row-centered unit vectors used by the v1938 utility matrix."""

    centered = value - value.mean(dim=1, keepdim=True)
    return functional.normalize(centered, dim=1)


def topk_distribution(
    utility: torch.Tensor, topk: int, temperature: float
) -> torch.Tensor:
    """Return the retained top-k softmax distribution for each utility row."""

    selected = torch.topk(utility, k=min(topk, utility.shape[1]), dim=1)
    masked = torch.full_like(utility, -1.0e9)
    masked.scatter_(1, selected.indices, selected.values)
    return torch.softmax(masked / float(temperature), dim=1)


def rowwise_mean_correlation(prediction: np.ndarray, truth: np.ndarray) -> float:
    """Return the v1938 float32 mean row-wise Pearson correlation."""

    predicted = torch.as_tensor(np.asarray(prediction, dtype=np.float32))
    expected = torch.as_tensor(np.asarray(truth, dtype=np.float32))
    predicted = predicted - predicted.mean(dim=1, keepdim=True)
    expected = expected - expected.mean(dim=1, keepdim=True)
    rows = (predicted * expected).sum(dim=1) / torch.clamp(
        predicted.norm(dim=1) * expected.norm(dim=1), min=1.0e-8
    )
    return float(rows.mean().detach().cpu())


def _string_axis(archive: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    """Read one one-dimensional string axis from a verified NPZ archive."""

    if key not in archive.files:
        raise HopfieldInputError(f"artifact does not declare {key}")
    axis = np.asarray(archive[key]).astype(str)
    if axis.ndim != 1 or axis.size == 0 or len(set(axis.tolist())) != axis.size:
        raise HopfieldInputError(f"{key} must be a non-empty unique string axis")
    return axis


def _matrix(archive: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    """Read one finite two-dimensional float32 matrix from an NPZ archive."""

    if key not in archive.files:
        raise HopfieldInputError(f"artifact does not declare {key}")
    value = np.asarray(archive[key], dtype=np.float32)
    if value.ndim != 2 or value.shape[0] == 0 or value.shape[1] == 0:
        raise HopfieldInputError(f"{key} must be a non-empty matrix")
    if not np.isfinite(value).all():
        raise HopfieldInputError(f"{key} contains non-finite values")
    return value


def _standardize(
    values: dict[str, np.ndarray], *, scale: float = 1.0
) -> dict[str, np.ndarray]:
    """Standardize all splits from the combined fit-and-tune column moments."""

    reference = np.concatenate([values[split] for split in TRAIN_SPLITS], axis=0)
    mean = reference.mean(axis=0, keepdims=True)
    standard_deviation = reference.std(axis=0, keepdims=True)
    standard_deviation = np.where(standard_deviation > 1.0e-6, standard_deviation, 1.0)
    return {
        split: np.nan_to_num(
            (values[split] - mean) / standard_deviation,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)
        * np.float32(scale)
        for split in SPLITS
    }


def _representation(
    path: Path, prefix: str
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Read one source-derived split representation and its perturbation axes."""

    hold_suffix = "hold_proxy"
    values: dict[str, np.ndarray] = {}
    axes: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=True) as archive:
        for split in SPLITS:
            suffix = hold_suffix if split == "hold" else split
            values[split] = _matrix(archive, f"{prefix}_{suffix}")
            axis_key = f"perts_{suffix}"
            if split == "hold" and axis_key not in archive.files:
                axis_key = "perts_hold"
            axes[split] = _string_axis(archive, axis_key)
            if values[split].shape[0] != axes[split].shape[0]:
                raise HopfieldInputError(
                    f"{prefix} row count differs from the {split} perturbation axis"
                )
    return values, axes


def _load_response_targets(
    path: Path,
    metadata: ResponseTargetBundleMetadata,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Read the training-only response bundle without a hold response surface."""

    target_axes: dict[str, np.ndarray] = {}
    coefficient: dict[str, np.ndarray] = {}
    matched_delta: dict[str, np.ndarray] = {}
    gene_shift: dict[str, np.ndarray] = {}
    expected_keys = {
        "response_gene_ids",
        "perts_fit",
        "perts_tune",
        "perts_hold",
        "matched_delta_fit",
        "matched_delta_tune",
        "gene_shift_fit",
        "gene_shift_tune",
        "gene_shift_hold",
        "coefficient_targets_fit",
        "coefficient_targets_tune",
        "control_coefficients_fit",
        "control_coefficients_tune",
        "response_decoder",
        "response_rotation",
    }
    with np.load(path, allow_pickle=False) as targets:
        if set(targets.files) != expected_keys:
            raise HopfieldInputError("response target bundle has an unexpected schema")
        for name in targets.files:
            expected_digest = metadata.training_array_sha256.get(name)
            if expected_digest is None:
                raise HopfieldInputError(
                    f"response target metadata does not bind {name}"
                )
            if typed_array_sha256(np.asarray(targets[name])) != expected_digest:
                raise HopfieldInputError(
                    f"response target {name} differs from metadata"
                )
        genes = _string_axis(targets, "response_gene_ids")
        for split in SPLITS:
            target_axes[split] = _string_axis(targets, f"perts_{split}")
            gene_shift[split] = _matrix(targets, f"gene_shift_{split}")
        for split in TRAIN_SPLITS:
            coefficient[split] = _matrix(targets, f"coefficient_targets_{split}")
            matched_delta[split] = _matrix(targets, f"matched_delta_{split}")
        response_decoder = _matrix(targets, "response_decoder")
        response_rotation = _matrix(targets, "response_rotation")
    return (
        target_axes,
        coefficient,
        matched_delta,
        gene_shift,
        genes,
        response_decoder,
        response_rotation,
    )


def _validate_input_axes(
    *,
    representation_axes: dict[str, dict[str, np.ndarray]],
    target_axes: dict[str, np.ndarray],
    gene_shift: dict[str, np.ndarray],
    genes: np.ndarray,
) -> None:
    """Require every representation and hold shift to use the target axes."""

    for split in SPLITS:
        expected = target_axes[split]
        for label, axes in representation_axes.items():
            if not np.array_equal(axes[split], expected):
                raise HopfieldInputError(
                    f"{label} perturbation order differs from response targets for {split}"
                )
        if gene_shift[split].shape != (expected.size, genes.size):
            raise HopfieldInputError(f"gene_shift_{split} differs from declared axes")


def _require_representation_width(
    values: dict[str, np.ndarray], *, label: str, width: int
) -> None:
    """Require every split of one named representation to have its fixed width."""

    for split in SPLITS:
        if values[split].shape[1] != width:
            raise HopfieldInputError(
                f"{label}_{split} width must be {width}, got {values[split].shape[1]}"
            )


def _validate_response_contract(
    *,
    target_axes: dict[str, np.ndarray],
    coefficient: dict[str, np.ndarray],
    matched_delta: dict[str, np.ndarray],
    genes: np.ndarray,
    response_decoder: np.ndarray,
    response_rotation: np.ndarray,
) -> None:
    """Require response dimensions and ordered axes to match bundle metadata."""

    for split in TRAIN_SPLITS:
        if matched_delta[split].shape != (target_axes[split].size, genes.size):
            raise HopfieldInputError(
                f"matched_delta_{split} differs from declared axes"
            )
        if coefficient[split].shape[0] != target_axes[split].size:
            raise HopfieldInputError(
                f"coefficient_targets_{split} differs from its perturbation axis"
            )
    coordinate_count = coefficient["fit"].shape[1]
    if coordinate_count != RESPONSE_COORDINATE_COUNT:
        raise HopfieldInputError(
            f"coefficient width must be {RESPONSE_COORDINATE_COUNT}"
        )
    if genes.size != RESPONSE_GENE_COUNT:
        raise HopfieldInputError(f"response gene count must be {RESPONSE_GENE_COUNT}")
    if coefficient["tune"].shape[1] != coordinate_count:
        raise HopfieldInputError("fit and tune coefficient widths differ")
    if response_decoder.shape != (genes.size, coordinate_count):
        raise HopfieldInputError(
            "response_decoder differs from gene and coordinate axes"
        )
    if response_rotation.shape != (coordinate_count, coordinate_count):
        raise HopfieldInputError(
            "response_rotation differs from the declared coordinate axis"
        )


def _validate_response_metadata_axes(
    *,
    target_axes: dict[str, np.ndarray],
    genes: np.ndarray,
    metadata: ResponseTargetBundleMetadata,
) -> None:
    """Require response axes to match the ordered digests in bundle metadata."""

    for split, digest in (
        ("fit", metadata.base_metadata.fit_perturbations_sha256),
        ("tune", metadata.base_metadata.tune_perturbations_sha256),
        ("hold", metadata.base_metadata.hold_perturbations_sha256),
    ):
        if ordered_strings_sha256(target_axes[split].tolist()) != digest:
            raise HopfieldInputError(
                f"response target {split} perturbation order differs from metadata"
            )
    if (
        ordered_strings_sha256(genes.tolist())
        != metadata.base_metadata.response_gene_ids_sha256
    ):
        raise HopfieldInputError("response target gene order differs from metadata")


def load_hopfield_arrays(
    *,
    core83_path: Path,
    response40_path: Path,
    family64_path: Path,
    response_targets_path: Path,
    response_targets_metadata_path: Path,
    family64_scale: float = FAMILY64_SCALE,
) -> HopfieldArrays:
    """Assemble the v1938 187-value query rows from four declared artifacts."""

    core83, core_axes = _representation(core83_path, "core83")
    response40, response_axes = _representation(response40_path, "response40")
    family64, family_axes = _representation(family64_path, "family64")
    metadata = ResponseTargetBundleMetadata.model_validate_json(
        response_targets_metadata_path.read_text(encoding="utf-8")
    )
    if metadata.scoring_surface != CANONICAL_SCORING_SURFACE:
        raise HopfieldInputError(
            "response target metadata names another scoring surface"
        )
    if "hopfield" not in metadata.model_consumers:
        raise HopfieldInputError("response target metadata does not name Hopfield")
    (
        target_axes,
        coefficient,
        matched_delta,
        gene_shift,
        genes,
        response_decoder,
        response_rotation,
    ) = _load_response_targets(response_targets_path, metadata)
    _require_representation_width(
        response40, label="response40", width=RESPONSE40_WIDTH
    )
    _require_representation_width(family64, label="family64", width=FAMILY64_WIDTH)
    _validate_input_axes(
        representation_axes={
            "core83": core_axes,
            "response40": response_axes,
            "family64": family_axes,
        },
        target_axes=target_axes,
        gene_shift=gene_shift,
        genes=genes,
    )
    _validate_response_contract(
        target_axes=target_axes,
        coefficient=coefficient,
        matched_delta=matched_delta,
        genes=genes,
        response_decoder=response_decoder,
        response_rotation=response_rotation,
    )
    _validate_response_metadata_axes(
        target_axes=target_axes,
        genes=genes,
        metadata=metadata,
    )
    descriptor = _standardize(
        {
            split: np.concatenate([core83[split], response40[split]], axis=1)
            for split in SPLITS
        }
    )
    normalized_family64 = _standardize(family64, scale=family64_scale)
    feature = {
        split: np.concatenate(
            [descriptor[split], normalized_family64[split]], axis=1
        ).astype(np.float32)
        for split in SPLITS
    }
    source_digests = {
        "core83": sha256_file(core83_path),
        "response40": sha256_file(response40_path),
        "family64": sha256_file(family64_path),
        "response_targets": sha256_file(response_targets_path),
        "response_targets_metadata": sha256_file(response_targets_metadata_path),
    }
    digest_payload = json.dumps(
        {
            "family64_scale": family64_scale,
            "sources": source_digests,
            "variant_id": VARIANT_ID,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    bundle_digest = sha256_bytes(digest_payload)
    return HopfieldArrays(
        feature=feature,
        coefficient=coefficient,
        matched_delta=matched_delta,
        gene_shift=gene_shift,
        perturbations=target_axes,
        genes=genes,
        response_decoder=response_decoder,
        response_rotation=response_rotation,
        bundle_digest=bundle_digest,
        response_target_bundle_id=metadata.bundle_id,
        source_digests=source_digests,
    )


def load_global_control_scoring_truth(
    path: Path,
    metadata_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Read hold scoring truth and verify its byte and array provenance."""

    metadata = ResponseTargetBundleMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )
    if metadata.scoring_surface != CANONICAL_SCORING_SURFACE:
        raise HopfieldInputError("evaluation metadata names another scoring surface")
    expected_keys = {
        "response_gene_ids",
        "perts_fit",
        "perts_tune",
        "perts_hold",
        "global_delta_fit",
        "global_delta_tune",
        "global_delta_hold",
        "counts_fit",
        "counts_tune",
        "counts_hold",
    }
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != expected_keys:
            raise HopfieldInputError(
                "global-control scoring truth has an unexpected schema"
            )
        for name in archive.files:
            expected_digest = metadata.base_metadata.scoring_array_sha256.get(name)
            if expected_digest is None:
                raise HopfieldInputError(
                    f"response metadata does not bind scoring {name}"
                )
            if typed_array_sha256(np.asarray(archive[name])) != expected_digest:
                raise HopfieldInputError(f"scoring truth {name} differs from metadata")
        truth = _matrix(archive, "global_delta_hold")
        perturbations = _string_axis(archive, "perts_hold")
        genes = _string_axis(archive, "response_gene_ids")
    return truth, perturbations, genes, metadata.bundle_id


def initialized_parameter_digests(model: HopfieldEncoder) -> dict[str, str]:
    """Return typed array digests for every initialized encoder parameter."""

    return {
        name: typed_array_sha256(parameter.detach().cpu().numpy())
        for name, parameter in model.state_dict().items()
    }


def checkpoint_payload(
    model: HopfieldEncoder,
    *,
    arrays: HopfieldArrays,
    config: HopfieldConstructionConfig,
    epoch: int,
) -> dict[str, Any]:
    """Build one weights-only-loadable checkpoint with complete architecture identity."""

    return {
        "schema_version": 1,
        "variant_id": config.variant_id,
        "bundle_digest": arrays.bundle_digest,
        "feature_dim": arrays.feature_dim,
        "hidden_dim": config.hidden_dim,
        "latent_dim": config.latent_dim,
        "seed": config.seed,
        "epoch": epoch,
        "state_dict": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
    }


def load_checkpoint(
    path: Path, *, device: torch.device
) -> tuple[dict[str, Any], HopfieldEncoder]:
    """Load one governed checkpoint and reconstruct its declared encoder."""

    loaded = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(loaded, dict):
        raise HopfieldInputError("Hopfield checkpoint must contain a mapping")
    required = {
        "bundle_digest",
        "feature_dim",
        "hidden_dim",
        "latent_dim",
        "seed",
        "state_dict",
    }
    missing = sorted(required - set(loaded))
    if missing:
        raise HopfieldInputError(
            f"Hopfield checkpoint lacks required fields: {', '.join(missing)}"
        )
    model = HopfieldEncoder(
        int(loaded["feature_dim"]),
        int(loaded["hidden_dim"]),
        int(loaded["latent_dim"]),
    ).to(device)
    state = loaded["state_dict"]
    if not isinstance(state, dict):
        raise HopfieldInputError("Hopfield checkpoint state_dict must be a mapping")
    model.load_state_dict(state)
    return loaded, model


def _whitened_pca_bank(memory: torch.Tensor, rank: int) -> torch.Tensor:
    """Apply whitened-PCA reconstruction without leaving the device."""

    value = memory.to(torch.float64)
    mean = value.mean(dim=0, keepdim=True)
    standard_deviation = value.std(dim=0, correction=0, keepdim=True).clamp_min(1.0e-6)
    whitened = (value - mean) / standard_deviation
    left, singular, right = torch.linalg.svd(whitened, full_matrices=False)
    pivots = right.abs().argmax(dim=1)
    rows = torch.arange(right.shape[0], device=right.device)
    signs = torch.sign(right[rows, pivots])
    signs = torch.where(signs == 0.0, torch.ones_like(signs), signs)
    left = left * signs
    right = right * signs[:, None]
    kept = min(rank, right.shape[0])
    reconstruction = (left[:, :kept] * singular[:kept]) @ right[:kept] + whitened.mean(
        dim=0, keepdim=True
    )
    return (reconstruction * standard_deviation + mean).to(torch.float32)


def _smooth_bank(
    memory: torch.Tensor,
    coefficient_key: torch.Tensor,
    *,
    neighbor_count: int,
    blend: float,
) -> torch.Tensor:
    """Blend each denoised bank row with its nearest coefficient neighbors."""

    normalized = coefficient_key / coefficient_key.norm(dim=1, keepdim=True).clamp_min(
        1.0e-8
    )
    similarity = normalized @ normalized.T
    similarity.fill_diagonal_(-torch.inf)
    count = min(neighbor_count, max(similarity.shape[1] - 1, 1))
    neighbors = torch.topk(similarity, k=count, dim=1)
    weights = torch.softmax(neighbors.values, dim=1)
    neighbor_mean = torch.einsum("nk,nkd->nd", weights, memory[neighbors.indices])
    return (1.0 - blend) * memory + blend * neighbor_mean


def _predict_monitor_coefficients(
    model: HopfieldEncoder,
    memory_features: torch.Tensor,
    memory_coefficients: torch.Tensor,
    *,
    monitor_offset: int,
    monitor_rows: int,
    config: HopfieldTrainingConfig,
) -> np.ndarray:
    """Predict only the monitor split from one resident training memory."""
    with torch.no_grad():
        memory_embedding = model(memory_features)
        query = memory_embedding[monitor_offset : monitor_offset + monitor_rows]
        similarity = query @ memory_embedding.T
        rows = torch.arange(query.shape[0], device=query.device)
        similarity[rows, rows + monitor_offset] = -torch.inf
        selected = torch.topk(
            similarity,
            k=min(config.prediction_topk, similarity.shape[1]),
            dim=1,
        )
        selected_weights = torch.softmax(
            selected.values / config.similarity_temperature, dim=1
        )
        weights = torch.zeros_like(similarity)
        weights.scatter_(1, selected.indices, selected_weights)
        prediction = weights @ memory_coefficients
    return prediction.detach().cpu().numpy().astype(np.float32)


def hopfield_training_workload_bytes(
    model: HopfieldEncoder,
    arrays: HopfieldArrays,
    config: HopfieldTrainingConfig,
) -> int:
    """Return a conservative full-batch CUDA allocation bound from actual shapes."""
    rows = sum(arrays.feature[split].shape[0] for split in config.train_splits)
    coefficient_width = arrays.coefficient[config.train_splits[0]].shape[1]
    input_bytes = sum(
        arrays.feature[split].nbytes + arrays.coefficient[split].nbytes
        for split in config.train_splits
    )
    float_bytes = np.dtype(np.float32).itemsize
    square_bytes = rows * rows * float_bytes
    coefficient_bytes = rows * coefficient_width * float_bytes
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    return int(
        input_bytes + 8 * square_bytes + 8 * coefficient_bytes + 6 * parameter_bytes
    )


def require_hopfield_training_capacity(
    model: HopfieldEncoder,
    arrays: HopfieldArrays,
    config: HopfieldTrainingConfig,
    device: torch.device,
) -> CudaCapacityCheck | None:
    """Reject an oversized Hopfield bundle before moving any tensor to CUDA."""
    if device.type != "cuda":
        return None
    return require_cuda_capacity(
        device,
        operation="Hopfield full-batch training",
        workload_bytes=hopfield_training_workload_bytes(model, arrays, config),
        reserve_bytes=HOPFIELD_RESERVE_BYTES,
    )


def train_v1938_encoder(
    model: HopfieldEncoder,
    arrays: HopfieldArrays,
    config: HopfieldTrainingConfig,
    *,
    device: torch.device,
    record_score: ScoreRecorder,
    checkpoint_directory: Path,
) -> tuple[
    HopfieldEncoder, list[dict[str, float]], torch.optim.Optimizer, int, StateDict
]:
    """Run the selected v1938 full-batch objective and retain scored checkpoints."""

    configure_reproducible_torch(config.seed, device)
    model.to(device)
    features = torch.as_tensor(
        np.concatenate(
            [arrays.feature[split] for split in config.train_splits], axis=0
        ),
        device=device,
    )
    coefficients = torch.as_tensor(
        np.concatenate(
            [arrays.coefficient[split] for split in config.train_splits], axis=0
        ),
        device=device,
    )
    monitor_offset = sum(
        arrays.feature[split].shape[0]
        for split in config.train_splits
        if split != config.monitor_split
    )
    monitor_rows = arrays.feature[config.monitor_split].shape[0]
    utility = centered_l2(coefficients) @ centered_l2(coefficients).T
    utility.fill_diagonal_(-1.0e9)
    target = topk_distribution(
        utility, config.target_topk, config.target_temperature
    ).detach()
    bank = _whitened_pca_bank(coefficients, config.bank_rank)
    bank = _smooth_bank(
        bank,
        coefficients,
        neighbor_count=config.bank_neighbor_count,
        blend=config.bank_neighbor_blend,
    )
    normalized_bank = centered_l2(bank)
    bank_utility = centered_l2(coefficients) @ normalized_bank.T
    bank_utility.fill_diagonal_(-1.0e9)
    bank_target = topk_distribution(
        bank_utility,
        config.bank_posterior_topk,
        config.bank_posterior_temperature,
    ).detach()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        fused=device.type == "cuda",
    )
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    best_score = float("-inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    for epoch in range(1, config.epochs + 1):
        model.train()
        embedding = model(features)
        logits = embedding @ embedding.T / config.similarity_temperature
        logits.fill_diagonal_(-1.0e9)
        weights = torch.softmax(logits, dim=1)
        predicted_coefficients = weights @ coefficients
        kl_loss = functional.kl_div(
            functional.log_softmax(logits, dim=1), target, reduction="batchmean"
        )
        predicted_bank_logits = centered_l2(predicted_coefficients) @ normalized_bank.T
        predicted_bank_logits.fill_diagonal_(-1.0e9)
        bank_loss = functional.kl_div(
            functional.log_softmax(
                predicted_bank_logits / config.bank_posterior_temperature, dim=1
            ),
            bank_target,
            reduction="batchmean",
        )
        loss = kl_loss + config.bank_posterior_weight * bank_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if (
            epoch != 1
            and epoch % config.monitor_interval != 0
            and epoch != config.epochs
        ):
            continue
        model.eval()
        coefficient_prediction = _predict_monitor_coefficients(
            model,
            features,
            coefficients,
            monitor_offset=monitor_offset,
            monitor_rows=monitor_rows,
            config=config,
        )
        score = rowwise_mean_correlation(
            coefficient_prediction,
            arrays.coefficient[config.monitor_split],
        )
        measurement = record_score(score, epoch=epoch, step=epoch)
        observed_score = float(measurement.value)
        row = {
            "epoch": float(epoch),
            "loss": float(loss.detach().cpu()),
            "kl_loss": float(kl_loss.detach().cpu()),
            "bank_posterior_loss": float(bank_loss.detach().cpu()),
            "monitor_coeff_rowwise_mean_correlation": observed_score,
        }
        history.append(row)
        checkpoint = checkpoint_directory / f"epoch-{epoch:03d}.pt"
        torch.save(
            {
                "schema_version": 1,
                "variant_id": VARIANT_ID,
                "bundle_digest": arrays.bundle_digest,
                "seed": config.seed,
                "epoch": epoch,
                "monitor_score": observed_score,
                "state_dict": {
                    name: value.detach().cpu()
                    for name, value in model.state_dict().items()
                },
            },
            checkpoint,
        )
        if observed_score > best_score:
            best_score = observed_score
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if config.patience is not None and epochs_no_improve >= config.patience:
                break
    if best_state is None:
        raise HopfieldInputError("training did not emit a scored checkpoint")
    final_optimizer_state = optimizer.state_dict()
    model.load_state_dict(best_state)
    model.eval()
    return model, history, optimizer, best_epoch, final_optimizer_state


def predict_raw_gene_readout(
    model: HopfieldEncoder,
    arrays: HopfieldArrays,
    config: HopfieldInferenceConfig,
    *,
    device: torch.device,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, dict[str, float]],
]:
    """Apply exact fit-only v1938 retrieval and add the declared hold gene shift."""

    memory_features = torch.as_tensor(arrays.feature["fit"], device=device)
    memory_values = torch.as_tensor(arrays.matched_delta["fit"], device=device)
    memory_coefficients = torch.as_tensor(arrays.coefficient["fit"], device=device)
    with torch.no_grad():
        memory_embedding = model(memory_features)
    predictions: dict[str, np.ndarray] = {}
    coefficient_predictions: dict[str, np.ndarray] = {}
    attention: dict[str, dict[str, float]] = {}
    for split in SPLITS:
        with torch.no_grad():
            query = model(torch.as_tensor(arrays.feature[split], device=device))
            weights = torch.empty((0, 0), device=device)
            dense_weights = torch.empty((0, 0), device=device)
            for step in range(config.iterative_steps):
                similarities = query @ memory_embedding.T
                if split == "fit":
                    rows = torch.arange(arrays.feature[split].shape[0], device=device)
                    similarities[rows, rows] = -1.0e9
                selected = torch.topk(
                    similarities,
                    k=min(config.topk, similarities.shape[1]),
                    dim=1,
                )
                if config.adaptive_uncertainty_enabled:
                    max_sim = selected.values.max(dim=1, keepdim=True).values
                    gate = torch.sigmoid(config.adaptive_kappa * (config.adaptive_theta - max_sim))
                    tau = config.adaptive_tau_min + (config.adaptive_tau_max - config.adaptive_tau_min) * gate
                    weights = torch.softmax(selected.values / tau, dim=1)
                else:
                    weights = torch.softmax(selected.values / config.temperature, dim=1)
                dense_weights = torch.zeros_like(similarities)
                dense_weights.scatter_(1, selected.indices, weights)
                if step < config.iterative_steps - 1:
                    retrieved_query = dense_weights @ memory_embedding
                    query = functional.normalize(
                        (1.0 - config.step_blend) * query
                        + config.step_blend * retrieved_query,
                        p=2,
                        dim=-1,
                    )
            raw_hop = dense_weights @ memory_values
            coefficient_prediction = dense_weights @ memory_coefficients
            
            if config.dual_space_enabled and hasattr(arrays, "response_decoder") and arrays.response_decoder is not None:
                decoder = torch.as_tensor(arrays.response_decoder, device=device)
                basis_pred = coefficient_prediction @ decoder.T
                sims_all = query @ memory_embedding.T
                if split == "fit":
                    rows_m = torch.arange(arrays.feature[split].shape[0], device=device)
                    sims_all[rows_m, rows_m] = -1.0e9
                max_sim_query = sims_all.max(dim=1, keepdim=True).values
                mu = config.dual_space_base_weight + config.dual_space_ood_weight * torch.sigmoid(
                    1.0 * (config.dual_space_thresh - max_sim_query)
                )
                prediction = (1.0 - mu) * raw_hop + mu * basis_pred
            else:
                prediction = raw_hop

            if split == "hold":
                prediction = prediction + torch.as_tensor(
                    arrays.gene_shift["hold"], device=device
                )

            if config.prior_fusion_enabled and arrays.feature_dim >= 128:
                prior_slice = slice(64, 128) if arrays.feature_dim >= 192 else slice(0, 64)
                prior_fit = memory_features[:, prior_slice]
                prior_query = torch.as_tensor(arrays.feature[split][:, prior_slice], device=device)
                I_mat = torch.eye(prior_fit.shape[1], device=device)
                W_ridge = torch.linalg.solve(
                    prior_fit.T @ prior_fit + config.prior_ridge_lambda * I_mat,
                    prior_fit.T @ memory_values,
                )
                prior_pred = prior_query @ W_ridge
                if split == "hold":
                    prior_pred = prior_pred + torch.as_tensor(
                        arrays.gene_shift["hold"], device=device
                    )
                max_sim_query = (query @ memory_embedding.T).max(dim=1, keepdim=True).values
                blend_gate = config.prior_blend_weight * torch.sigmoid(
                    1.0 * (config.prior_blend_thresh - max_sim_query)
                )
                prediction = (1.0 - blend_gate) * prediction + blend_gate * prior_pred

            if config.residual_correction_enabled:
                sims_fit = memory_embedding @ memory_embedding.T
                rows_fit = torch.arange(memory_features.shape[0], device=device)
                sims_fit[rows_fit, rows_fit] = -1.0e9
                w_fit = torch.softmax(sims_fit / config.adaptive_tau_min, dim=1)
                residuals_fit = memory_values - (w_fit @ memory_values)
                I_feat = torch.eye(memory_features.shape[1], device=device)
                W_res = torch.linalg.solve(
                    memory_features.T @ memory_features + config.residual_ridge_lambda * I_feat,
                    memory_features.T @ residuals_fit,
                )
                query_feat = torch.as_tensor(arrays.feature[split], device=device)
                res_pred = query_feat @ W_res
                prediction = prediction + config.residual_weight * res_pred

            if config.snr_weighting_enabled:
                gene_var = memory_values.var(dim=0, keepdim=True)
                med_var = gene_var.median()
                w_snr = (gene_var / (gene_var + config.snr_alpha * med_var)) ** config.snr_power
                prediction = prediction * w_snr
            entropy = -(weights * torch.log(torch.clamp(weights, min=1.0e-8))).sum(
                dim=1
            )
        predictions[split] = prediction.detach().cpu().numpy().astype(np.float32)
        coefficient_predictions[split] = (
            coefficient_prediction.detach().cpu().numpy().astype(np.float32)
        )
        attention[split] = {
            "entropy_mean": float(entropy.mean().detach().cpu()),
            "effective_support_mean": float(torch.exp(entropy).mean().detach().cpu()),
            "max_weight_mean": float(weights.max(dim=1).values.mean().detach().cpu()),
        }
    return predictions, coefficient_predictions, attention
