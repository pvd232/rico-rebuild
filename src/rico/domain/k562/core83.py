"""Build the exact v1938 ctrl19 plus control-coefficient SVD descriptor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.lib.npyio import NpzFile
from pydantic import BaseModel, ConfigDict, Field

from rico.config import Core83Config
from rico.domain.k562.control_programs import write_deterministic_npz
from rico.domain.k562.ctrl19_holdout import Ctrl19HoldoutMetadata
from rico.domain.k562.response_targets import ResponseTargetBaseMetadata
from rico.files import write_bytes_atomic
from rico.hashing import ordered_strings_sha256, sha256_file, typed_array_sha256
from rico.serialization import model_json_bytes


class Core83RidgeCandidate(BaseModel):
    """Record one fit-only ridge penalty and its tune correlation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    penalty: float = Field(gt=0.0)
    tune_row_correlation: float = Field(ge=-1.0, le=1.0)


class Core83RidgeDiagnostics(BaseModel):
    """Record the fit-to-tune selection used for hold coefficients."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["fit_tune_selected_ridge_hold"] = "fit_tune_selected_ridge_hold"
    selected_penalty: float = Field(gt=0.0)
    selected_tune_row_correlation: float = Field(ge=-1.0, le=1.0)
    candidates: tuple[Core83RidgeCandidate, ...] = Field(min_length=1)


class Core83Metadata(BaseModel):
    """Bind core83 rows to their exact axes, sources, and v1938 transform."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    kernel: Literal["control_state_coeff_svd_float32_apply_v1"] = (
        "control_state_coeff_svd_float32_apply_v1"
    )
    control_dimensions: int = Field(gt=0)
    coefficient_dimensions: Literal[210] = 210
    tail_dimensions: Literal[64] = 64
    dimensions: int = Field(gt=0)
    fit_count: int = Field(gt=0)
    tune_count: int = Field(gt=0)
    hold_count: int = Field(gt=0)
    hold_response_rows_read: Literal[0] = 0
    fit_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tune_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    hold_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_artifact_sha256: dict[str, str]
    source_array_sha256: dict[str, str]
    output_array_sha256: dict[str, str]
    transform_array_sha256: dict[str, str]
    predicted_hold_coefficients_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ridge: Core83RidgeDiagnostics
    svd_backend: Literal["numpy_svd"] = "numpy_svd"
    svd_seed: Literal[0] = 0
    svd_sign_mode: Literal["none"] = "none"
    singular_values: tuple[float, ...] = Field(min_length=1)
    active_tail_dimensions: int = Field(ge=0, le=64)
    standard_deviation_floor: float = Field(gt=0.0)
    activity_relative_threshold: float = Field(gt=0.0)
    activity_absolute_threshold: float = Field(gt=0.0)


@dataclass(frozen=True)
class Core83Build:
    """Carry split core83 rows and their retained metadata."""

    arrays: dict[str, np.ndarray]
    metadata: Core83Metadata


@dataclass(frozen=True)
class _Core83Inputs:
    """Carry validated ctrl19 and true matched-control coefficient rows."""

    ctrl19_fit: np.ndarray
    ctrl19_tune: np.ndarray
    ctrl19_hold: np.ndarray
    coefficient_fit: np.ndarray
    coefficient_tune: np.ndarray
    perts_fit: np.ndarray
    perts_tune: np.ndarray
    perts_hold: np.ndarray


@dataclass(frozen=True)
class _TargetArtifact:
    """Carry validated response-target arrays used by core83."""

    metadata: ResponseTargetBaseMetadata
    coefficient_fit: np.ndarray
    coefficient_tune: np.ndarray
    axes: dict[str, np.ndarray]


@dataclass(frozen=True)
class _DescriptorArtifact:
    """Carry validated ctrl19 arrays used by core83."""

    metadata: Ctrl19HoldoutMetadata
    ctrl19: dict[str, np.ndarray]
    axes: dict[str, np.ndarray]


def _array_digests(arrays: dict[str, np.ndarray]) -> dict[str, str]:
    """Digest every named array with its dtype and shape."""
    return {name: typed_array_sha256(value) for name, value in arrays.items()}


def _labels(values: np.ndarray) -> tuple[str, ...]:
    """Return one normalized ordered string axis."""
    return tuple(np.asarray(values).astype(str).tolist())


def _validate_archive(
    archive: NpzFile,
    expected_digests: dict[str, str],
    *,
    label: str,
) -> None:
    """Reject archive schema or array bytes that differ from metadata."""
    if set(archive.files) != set(expected_digests):
        raise ValueError(f"{label} differs from its metadata schema")
    for name, digest in expected_digests.items():
        if typed_array_sha256(np.asarray(archive[name])) != digest:
            raise ValueError(f"{label} array bytes changed: {name}")


def _load_target_artifact(
    path: Path,
    metadata_path: Path,
) -> _TargetArtifact:
    """Load the validated matched-control coefficients and target axes."""
    metadata = ResponseTargetBaseMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )
    with np.load(path, allow_pickle=False) as archive:
        _validate_archive(
            archive,
            metadata.training_array_sha256,
            label="response-target base",
        )
        required = {
            "control_coefficients_fit",
            "control_coefficients_tune",
            "perts_fit",
            "perts_tune",
            "perts_hold",
        }
        if not required.issubset(archive.files):
            raise ValueError("response-target base lacks control coefficients")
        coefficient_fit = np.asarray(
            archive["control_coefficients_fit"], dtype=np.float32, order="C"
        )
        coefficient_tune = np.asarray(
            archive["control_coefficients_tune"], dtype=np.float32, order="C"
        )
        axes = {
            split: np.asarray(archive[f"perts_{split}"]).astype(str)
            for split in ("fit", "tune", "hold")
        }
    return _TargetArtifact(
        metadata=metadata,
        coefficient_fit=coefficient_fit,
        coefficient_tune=coefficient_tune,
        axes=axes,
    )


def _load_descriptor_artifact(
    path: Path,
    metadata_path: Path,
) -> _DescriptorArtifact:
    """Load the validated ctrl19 rows and their perturbation axes."""
    metadata = Ctrl19HoldoutMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )
    with np.load(path, allow_pickle=False) as archive:
        _validate_archive(
            archive,
            metadata.array_sha256,
            label="ctrl19 holdout",
        )
        required = {
            "ctrl19_fit",
            "ctrl19_tune",
            "ctrl19_hold",
            "perts_fit",
            "perts_tune",
            "perts_hold",
        }
        if not required.issubset(archive.files):
            raise ValueError("ctrl19 holdout lacks raw descriptor arrays")
        axes = {
            split: np.asarray(archive[f"perts_{split}"]).astype(str)
            for split in ("fit", "tune", "hold")
        }
        ctrl19 = {
            split: np.asarray(archive[f"ctrl19_{split}"], dtype=np.float32, order="C")
            for split in ("fit", "tune", "hold")
        }
    return _DescriptorArtifact(metadata=metadata, ctrl19=ctrl19, axes=axes)


def _require_matching_axes(
    target: _TargetArtifact,
    descriptor: _DescriptorArtifact,
) -> None:
    """Reject any perturbation-order difference across the two artifacts."""
    for split in ("fit", "tune", "hold"):
        if _labels(target.axes[split]) != _labels(descriptor.axes[split]):
            raise ValueError(f"{split} perturbation order differs across inputs")


def _validate_source_metadata(
    target: _TargetArtifact,
    descriptor: _DescriptorArtifact,
) -> None:
    """Require the exact historical source dimensions and projection."""
    if target.metadata.coordinate_count != 210:
        raise ValueError("core83 requires exactly 210 response coordinates")
    if target.metadata.control_coefficient_projection != (
        "centered_response_decoder_ridge"
    ):
        raise ValueError("core83 requires source-derived matched-control coefficients")
    if target.metadata.control_coefficient_projection_ridge != 1.0e-3:
        raise ValueError("core83 requires the historical coefficient projector ridge")


def _validate_axes(
    target: _TargetArtifact,
    descriptor: _DescriptorArtifact,
    expected_rows: dict[str, int],
) -> None:
    """Require every axis digest and split count declared by source metadata."""
    expected_digests = {
        "fit": target.metadata.fit_perturbations_sha256,
        "tune": target.metadata.tune_perturbations_sha256,
        "hold": target.metadata.hold_perturbations_sha256,
    }
    for split, axis in target.axes.items():
        if ordered_strings_sha256(_labels(axis)) != expected_digests[split]:
            raise ValueError(f"{split} perturbation order differs from metadata")
        if axis.shape != (expected_rows[split],):
            raise ValueError(f"{split} perturbation axis has an unexpected length")
    descriptor_rows = {
        "fit": descriptor.metadata.fit_rows,
        "tune": descriptor.metadata.tune_rows,
        "hold": descriptor.metadata.hold_rows,
    }
    if descriptor_rows != expected_rows:
        raise ValueError("ctrl19 and response-target split counts differ")


def _validate_numeric_inputs(
    target: _TargetArtifact,
    descriptor: _DescriptorArtifact,
    expected_rows: dict[str, int],
) -> None:
    """Require exact matrix shapes and finite source values."""
    for split, matrix in descriptor.ctrl19.items():
        expected_shape = (expected_rows[split], descriptor.metadata.control_dimensions)
        if matrix.shape != expected_shape:
            raise ValueError(
                f"control state {split} shape differs from its declared axes"
            )
    if target.coefficient_fit.shape != (expected_rows["fit"], 210):
        raise ValueError("fit control coefficients must have shape [fit,210]")
    if target.coefficient_tune.shape != (expected_rows["tune"], 210):
        raise ValueError("tune control coefficients must have shape [tune,210]")
    numeric = (
        *descriptor.ctrl19.values(),
        target.coefficient_fit,
        target.coefficient_tune,
    )
    if not all(np.isfinite(value).all() for value in numeric):
        raise ValueError("core83 source arrays must be finite")


def _load_inputs(
    response_target_base: Path,
    response_target_base_metadata: Path,
    ctrl19_holdout: Path,
    ctrl19_holdout_metadata: Path,
) -> tuple[_Core83Inputs, dict[str, str], dict[str, str]]:
    """Load and join the two source artifacts at their exact perturbation axes."""
    target = _load_target_artifact(
        response_target_base,
        response_target_base_metadata,
    )
    descriptor = _load_descriptor_artifact(
        ctrl19_holdout,
        ctrl19_holdout_metadata,
    )
    _require_matching_axes(target, descriptor)
    _validate_source_metadata(target, descriptor)
    expected_rows = {
        "fit": target.metadata.fit_perturbation_count,
        "tune": target.metadata.tune_perturbation_count,
        "hold": target.metadata.hold_perturbation_count,
    }
    _validate_axes(target, descriptor, expected_rows)
    _validate_numeric_inputs(target, descriptor, expected_rows)

    sources = {
        "response_target_base": sha256_file(response_target_base),
        "response_target_base_metadata": sha256_file(response_target_base_metadata),
        "ctrl19_holdout": sha256_file(ctrl19_holdout),
        "ctrl19_holdout_metadata": sha256_file(ctrl19_holdout_metadata),
    }
    source_arrays = {
        "ctrl19_fit": typed_array_sha256(descriptor.ctrl19["fit"]),
        "ctrl19_tune": typed_array_sha256(descriptor.ctrl19["tune"]),
        "ctrl19_hold": typed_array_sha256(descriptor.ctrl19["hold"]),
        "control_coefficients_fit": typed_array_sha256(target.coefficient_fit),
        "control_coefficients_tune": typed_array_sha256(target.coefficient_tune),
    }
    return (
        _Core83Inputs(
            ctrl19_fit=descriptor.ctrl19["fit"],
            ctrl19_tune=descriptor.ctrl19["tune"],
            ctrl19_hold=descriptor.ctrl19["hold"],
            coefficient_fit=target.coefficient_fit,
            coefficient_tune=target.coefficient_tune,
            perts_fit=target.axes["fit"],
            perts_tune=target.axes["tune"],
            perts_hold=target.axes["hold"],
        ),
        sources,
        source_arrays,
    )


def _row_correlation_mean(left: np.ndarray, right: np.ndarray) -> float:
    """Return mean rowwise Pearson correlation for two same-shape matrices."""
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"row-correlation shapes differ: {x.shape} != {y.shape}")
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    denominator = np.maximum(
        np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1),
        1.0e-12,
    )
    return float(np.mean(np.sum(x * y, axis=1) / denominator))


def _ridge_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    predict_x: np.ndarray,
    penalty: float,
) -> np.ndarray:
    """Fit a ridge map with an unregularized intercept and predict rows."""
    x = np.asarray(train_x, dtype=np.float64)
    y = np.asarray(train_y, dtype=np.float64)
    prediction = np.asarray(predict_x, dtype=np.float64)
    x_augmented = np.concatenate(
        (x, np.ones((x.shape[0], 1), dtype=np.float64)), axis=1
    )
    prediction_augmented = np.concatenate(
        (prediction, np.ones((prediction.shape[0], 1), dtype=np.float64)), axis=1
    )
    gram = x_augmented.T @ x_augmented
    regularizer = np.eye(gram.shape[0], dtype=np.float64) * float(penalty)
    regularizer[-1, -1] = 0.0
    coefficients = np.linalg.solve(
        gram + regularizer,
        x_augmented.T @ y,
    )
    return np.asarray(prediction_augmented @ coefficients, dtype=np.float32)


def _predict_hold_coefficients(
    inputs: _Core83Inputs,
    penalties: tuple[float, ...],
) -> tuple[np.ndarray, Core83RidgeDiagnostics]:
    """Select on tune rows, refit on fit+tune, and predict hold coefficients."""
    candidates: list[Core83RidgeCandidate] = []
    best_score = -np.inf
    best_penalty = float(penalties[0])
    for penalty in penalties:
        if not np.isfinite(penalty) or penalty <= 0.0:
            raise ValueError("core83 ridge penalties must be finite and positive")
        tune_prediction = _ridge_predict(
            inputs.ctrl19_fit,
            inputs.coefficient_fit,
            inputs.ctrl19_tune,
            penalty,
        )
        score = _row_correlation_mean(tune_prediction, inputs.coefficient_tune)
        candidates.append(
            Core83RidgeCandidate(
                penalty=float(penalty),
                tune_row_correlation=score,
            )
        )
        if score > best_score:
            best_score = score
            best_penalty = float(penalty)

    hold = _ridge_predict(
        np.concatenate((inputs.ctrl19_fit, inputs.ctrl19_tune), axis=0),
        np.concatenate((inputs.coefficient_fit, inputs.coefficient_tune), axis=0),
        inputs.ctrl19_hold,
        best_penalty,
    )
    return hold, Core83RidgeDiagnostics(
        selected_penalty=best_penalty,
        selected_tune_row_correlation=best_score,
        candidates=tuple(candidates),
    )


def _fit_transform(
    inputs: _Core83Inputs,
    config: Core83Config,
) -> dict[str, np.ndarray]:
    """Fit the v1938 ctrl19 z-score and coefficient-SVD tail transform."""
    ctrl_train = np.concatenate(
        (
            np.asarray(inputs.ctrl19_fit, dtype=np.float32),
            np.asarray(inputs.ctrl19_tune, dtype=np.float32),
        ),
        axis=0,
    )
    ctrl_mean = ctrl_train.mean(axis=0, keepdims=True).astype(np.float32)
    ctrl_std = np.maximum(
        ctrl_train.std(axis=0, keepdims=True).astype(np.float32),
        config.standard_deviation_floor,
    )

    coefficient_train = np.concatenate(
        (
            np.asarray(inputs.coefficient_fit, dtype=np.float32),
            np.asarray(inputs.coefficient_tune, dtype=np.float32),
        ),
        axis=0,
    ).astype(np.float64)
    coefficient_mean = coefficient_train.mean(axis=0, keepdims=True)
    centered = coefficient_train - coefficient_mean
    _left, singular_values, right = np.linalg.svd(centered, full_matrices=False)
    components = right[: config.tail_dimensions].astype(np.float32)
    if components.shape[0] < config.tail_dimensions:
        components = np.vstack(
            (
                components,
                np.zeros(
                    (
                        config.tail_dimensions - components.shape[0],
                        centered.shape[1],
                    ),
                    dtype=np.float32,
                ),
            )
        )
    fit_tune_scores = (centered @ components.T).astype(np.float32)
    score_mean = fit_tune_scores.mean(axis=0, keepdims=True).astype(np.float32)
    score_std = np.maximum(
        fit_tune_scores.std(axis=0, keepdims=True).astype(np.float32),
        config.standard_deviation_floor,
    )
    threshold = max(
        float(singular_values[0]) * config.activity_relative_threshold,
        config.activity_absolute_threshold,
    )
    active = (singular_values[: components.shape[0]] > threshold).astype(np.float32)
    if active.shape[0] < components.shape[0]:
        active = np.pad(
            active,
            (0, components.shape[0] - active.shape[0]),
            constant_values=0.0,
        )
    return {
        "ctrl19_mean": ctrl_mean,
        "ctrl19_std": ctrl_std,
        "coeff210_mean": coefficient_mean.astype(np.float32),
        "components": components,
        "score_mean": score_mean,
        "score_std": score_std,
        "active": active.reshape(1, -1).astype(np.float32),
        "signs": np.ones((1, components.shape[0]), dtype=np.float32),
        "singular_values": singular_values[: components.shape[0]].astype(np.float32),
    }


def _apply_transform(
    ctrl19: np.ndarray,
    coefficients: np.ndarray,
    transform: dict[str, np.ndarray],
) -> np.ndarray:
    """Apply the fitted v1938 transform to one split."""
    ctrl_standardized = (
        (np.asarray(ctrl19, dtype=np.float32) - transform["ctrl19_mean"])
        / transform["ctrl19_std"]
    ).astype(np.float32)
    scores = (
        np.asarray(coefficients, dtype=np.float32) - transform["coeff210_mean"]
    ) @ transform["components"].T
    tail = (
        (scores - transform["score_mean"])
        / transform["score_std"]
        * transform["active"]
        * transform["signs"]
    ).astype(np.float32)
    return np.concatenate((ctrl_standardized, tail), axis=1).astype(np.float32)


def build_core83(
    *,
    response_target_base: Path,
    response_target_base_metadata: Path,
    ctrl19_holdout: Path,
    ctrl19_holdout_metadata: Path,
    config: Core83Config,
) -> Core83Build:
    """Build exact v1938 core83 fit, tune, and hold-proxy rows."""
    if config.tail_dimensions != 64:
        raise ValueError("core83 requires exactly 64 coefficient-tail dimensions")
    inputs, sources, source_arrays = _load_inputs(
        response_target_base,
        response_target_base_metadata,
        ctrl19_holdout,
        ctrl19_holdout_metadata,
    )
    hold_coefficients, ridge = _predict_hold_coefficients(
        inputs,
        config.ridge_penalties,
    )
    transform = _fit_transform(inputs, config)
    fit = _apply_transform(
        inputs.ctrl19_fit,
        inputs.coefficient_fit,
        transform,
    )
    tune = _apply_transform(
        inputs.ctrl19_tune,
        inputs.coefficient_tune,
        transform,
    )
    hold = _apply_transform(inputs.ctrl19_hold, hold_coefficients, transform)
    output_width = inputs.ctrl19_fit.shape[1] + config.tail_dimensions
    if any(matrix.shape[1] != output_width for matrix in (fit, tune, hold)):
        raise ValueError(
            "core descriptor width differs from control state plus SVD tail"
        )
    if not all(np.isfinite(matrix).all() for matrix in (fit, tune, hold)):
        raise ValueError("core83 output rows must be finite")
    arrays = {
        "core83_fit": fit,
        "core83_tune": tune,
        "core83_hold_proxy": hold,
        "perts_fit": inputs.perts_fit,
        "perts_tune": inputs.perts_tune,
        "perts_hold": inputs.perts_hold,
    }
    metadata = Core83Metadata(
        control_dimensions=inputs.ctrl19_fit.shape[1],
        dimensions=output_width,
        fit_count=fit.shape[0],
        tune_count=tune.shape[0],
        hold_count=hold.shape[0],
        fit_perturbations_sha256=ordered_strings_sha256(_labels(inputs.perts_fit)),
        tune_perturbations_sha256=ordered_strings_sha256(_labels(inputs.perts_tune)),
        hold_perturbations_sha256=ordered_strings_sha256(_labels(inputs.perts_hold)),
        source_artifact_sha256=sources,
        source_array_sha256=source_arrays,
        output_array_sha256=_array_digests(arrays),
        transform_array_sha256=_array_digests(transform),
        predicted_hold_coefficients_sha256=typed_array_sha256(hold_coefficients),
        ridge=ridge,
        singular_values=tuple(
            float(value) for value in transform["singular_values"].tolist()
        ),
        active_tail_dimensions=int(np.sum(transform["active"])),
        standard_deviation_floor=config.standard_deviation_floor,
        activity_relative_threshold=config.activity_relative_threshold,
        activity_absolute_threshold=config.activity_absolute_threshold,
    )
    return Core83Build(arrays=arrays, metadata=metadata)


def write_core83(
    destination: Path,
    metadata_destination: Path,
    result: Core83Build,
) -> None:
    """Persist core83 arrays and exact reconstruction metadata."""
    write_deterministic_npz(destination, **result.arrays)
    write_bytes_atomic(metadata_destination, model_json_bytes(result.metadata))
