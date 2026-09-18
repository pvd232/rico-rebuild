"""Build the historical fit-only 40-dimensional response descriptor."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.cluster import SpectralClustering

from rico.config import Response40Config
from rico.domain.k562.control_programs import write_deterministic_npz
from rico.files import write_bytes_atomic
from rico.hashing import ordered_strings_sha256, typed_array_sha256
from rico.serialization import model_json_bytes


class Response40Metadata(BaseModel):
    """Bind one response40 matrix to its ordered inputs and exact kernel."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    kernel: Literal["fit_only_response_block_family64_numpy_v1"] = (
        "fit_only_response_block_family64_numpy_v1"
    )
    dimensions: Literal[40] = 40
    fit_count: int = Field(gt=0)
    tune_count: int = Field(gt=0)
    hold_count: int = Field(gt=0)
    fit_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tune_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    hold_perturbations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    response40_sha256: dict[str, str]
    retrieval_topk: int = Field(gt=0)
    retrieval_temperature: float = Field(gt=0.0)
    tune_direct_row_correlation: float = Field(ge=-1.0, le=1.0)
    fit_only_retrieval: Literal[True] = True


@dataclass(frozen=True)
class Response40Build:
    """Carry split response40 rows and their retained metadata."""

    arrays: dict[str, np.ndarray]
    metadata: Response40Metadata


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    """Read one closed NPZ archive into owned arrays."""
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]).copy() for name in archive.files}


def _labels(values: np.ndarray) -> tuple[str, ...]:
    """Return one normalized ordered string axis."""
    return tuple(np.asarray(values).astype(str).tolist())


def _require_axis(left: np.ndarray, right: np.ndarray, name: str) -> None:
    """Reject a changed perturbation order at an artifact join."""
    if _labels(left) != _labels(right):
        raise ValueError(f"{name} perturbation order differs across inputs")


def _signed_channels(values: np.ndarray) -> np.ndarray:
    """Split signed coefficient columns into positive and negative poles."""
    matrix = np.asarray(values, dtype=np.float32)
    return np.concatenate(
        [np.maximum(matrix, 0.0), np.maximum(-matrix, 0.0)], axis=1
    ).astype(np.float32)


def _mapper(labels: np.ndarray, count: int) -> np.ndarray:
    """Convert integer pole labels into a one-hot occupancy mapper."""
    indices = np.asarray(labels, dtype=np.int64)
    result = np.zeros((indices.shape[0], count), dtype=np.float32)
    result[np.arange(indices.shape[0]), indices] = 1.0
    return result


def _occupancy(rows: np.ndarray, mapper: np.ndarray) -> np.ndarray:
    """Normalize signed coefficient mass within declared response blocks."""
    values = np.asarray(rows, dtype=np.float64)
    numerator = values @ np.asarray(mapper, dtype=np.float64)
    denominator = np.maximum(values.sum(axis=1, keepdims=True), 1.0e-8)
    return (numerator / denominator).astype(np.float32)


def _components(
    coefficients: np.ndarray,
    rotation: np.ndarray,
    hard_mapper: np.ndarray,
    semantic_mapper: np.ndarray,
    spectral_mapper: np.ndarray,
) -> dict[str, np.ndarray]:
    """Map response coefficients into the historical 16+16+8 channels."""
    values = np.asarray(coefficients, dtype=np.float32)
    rotated = values @ np.asarray(rotation, dtype=np.float32)
    return {
        "hard16": _occupancy(_signed_channels(rotated), hard_mapper),
        "semantic16": _occupancy(_signed_channels(rotated), semantic_mapper),
        "spectral8": _occupancy(_signed_channels(rotated), spectral_mapper),
    }


def _retrieve(
    fit_query: np.ndarray,
    prediction_query: np.ndarray,
    fit_targets: np.ndarray,
    config: Response40Config,
) -> np.ndarray:
    """Retrieve one split from fit rows using the historical softmax kernel."""
    raw_fit = np.asarray(fit_query, dtype=np.float64)
    raw_prediction = np.asarray(prediction_query, dtype=np.float64)
    mean = raw_fit.mean(axis=0, keepdims=True)
    raw_std = raw_fit.std(axis=0, keepdims=True)
    scale = np.where(raw_std > config.standard_deviation_epsilon, raw_std, 1.0)
    fit = ((raw_fit - mean) / scale).astype(np.float32)
    prediction = ((raw_prediction - mean) / scale).astype(np.float32)
    fit /= np.maximum(
        np.linalg.norm(fit, axis=1, keepdims=True), config.l2_norm_epsilon
    )
    prediction /= np.maximum(
        np.linalg.norm(prediction, axis=1, keepdims=True), config.l2_norm_epsilon
    )
    similarity = prediction @ fit.T
    topk = min(config.retrieval_topk, similarity.shape[1])
    indices = np.argpartition(-similarity, kth=topk - 1, axis=1)[:, :topk]
    scores = np.take_along_axis(similarity, indices, axis=1)
    scores = scores / config.retrieval_temperature
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores).astype(np.float32)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0e-8)
    return np.sum(
        weights[:, :, None] * np.asarray(fit_targets, dtype=np.float32)[indices],
        axis=1,
    ).astype(np.float32)


def _standardize(
    fit_components: dict[str, np.ndarray],
    split_components: dict[str, np.ndarray],
    config: Response40Config,
) -> np.ndarray:
    """Apply fit-derived component scales and concatenate 16+16+8 columns."""
    ordered = []
    for name in ("hard16", "semantic16", "spectral8"):
        fit = np.asarray(fit_components[name], dtype=np.float64)
        values = np.asarray(split_components[name], dtype=np.float64)
        raw_std = fit.std(axis=0, keepdims=True)
        scale = np.where(raw_std > config.standard_deviation_epsilon, raw_std, 1.0)
        ordered.append(
            ((values - fit.mean(axis=0, keepdims=True)) / scale).astype(np.float32)
        )
    return np.concatenate(ordered, axis=1).astype(np.float32)


def _row_correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Return mean rowwise Pearson correlation for a tune diagnostic."""
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    denominator = np.maximum(
        np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1.0e-12
    )
    return float(np.mean(np.sum(x * y, axis=1) / denominator))


def build_response40(
    response_target_base: Path,
    response_block_definitions: Path,
    family64: Path,
    config: Response40Config,
) -> Response40Build:
    """Build fit rows and fit-only retrieved tune and hold response40 rows."""
    targets = _read_npz(response_target_base)
    definitions = _read_npz(response_block_definitions)
    family = _read_npz(family64)
    _require_axis(targets["perts_fit"], family["perts_fit"], "fit")
    _require_axis(targets["perts_tune"], family["perts_tune"], "tune")
    if "perts_hold_proxy" in family and "family64_hold_proxy" in family:
        family_hold_label_key = "perts_hold_proxy"
        family_hold_value_key = "family64_hold_proxy"
    elif "perts_hold" in family and "family64_hold" in family:
        family_hold_label_key = "perts_hold"
        family_hold_value_key = "family64_hold"
    else:
        raise ValueError("family64 hold labels and values must use one matching pair")
    _require_axis(targets["perts_hold"], family[family_hold_label_key], "hold")

    hard_labels = np.asarray(definitions["hard_block_labels"], dtype=np.int64)
    hard_mapper = _mapper(hard_labels, 16)
    semantic_mapper = np.asarray(definitions["semantic_block_map"], dtype=np.float32)
    spectral_labels = SpectralClustering(
        n_clusters=config.spectral_block_count,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=config.spectral_random_seed,
        n_init=config.spectral_initializations,
    ).fit_predict(np.asarray(definitions["similarity_graph"], dtype=np.float64))
    spectral_mapper = _mapper(spectral_labels, config.spectral_block_count)
    rotation = np.asarray(definitions["rotation"], dtype=np.float32)

    fit_components = _components(
        targets["control_coefficients_fit"],
        rotation,
        hard_mapper,
        semantic_mapper,
        spectral_mapper,
    )
    tune_direct_components = _components(
        targets["control_coefficients_tune"],
        rotation,
        hard_mapper,
        semantic_mapper,
        spectral_mapper,
    )
    fit_query = np.asarray(family["family64_fit"], dtype=np.float32)
    tune_query = np.asarray(family["family64_tune"], dtype=np.float32)
    hold_query = np.asarray(family[family_hold_value_key], dtype=np.float32)
    tune_components = {
        name: _retrieve(fit_query, tune_query, values, config)
        for name, values in fit_components.items()
    }
    hold_components = {
        name: _retrieve(fit_query, hold_query, values, config)
        for name, values in fit_components.items()
    }
    fit = _standardize(fit_components, fit_components, config)
    tune = _standardize(fit_components, tune_components, config)
    hold = _standardize(fit_components, hold_components, config)
    tune_direct = _standardize(fit_components, tune_direct_components, config)
    arrays = {
        "response40_fit": fit,
        "response40_tune": tune,
        "response40_hold_proxy": hold,
        "perts_fit": np.asarray(targets["perts_fit"]).astype(str),
        "perts_tune": np.asarray(targets["perts_tune"]).astype(str),
        "perts_hold": np.asarray(targets["perts_hold"]).astype(str),
    }
    metadata = Response40Metadata(
        fit_count=fit.shape[0],
        tune_count=tune.shape[0],
        hold_count=hold.shape[0],
        fit_perturbations_sha256=ordered_strings_sha256(_labels(arrays["perts_fit"])),
        tune_perturbations_sha256=ordered_strings_sha256(_labels(arrays["perts_tune"])),
        hold_perturbations_sha256=ordered_strings_sha256(_labels(arrays["perts_hold"])),
        response40_sha256={
            "fit": typed_array_sha256(fit),
            "tune": typed_array_sha256(tune),
            "hold_proxy": typed_array_sha256(hold),
        },
        retrieval_topk=min(config.retrieval_topk, fit.shape[0]),
        retrieval_temperature=config.retrieval_temperature,
        tune_direct_row_correlation=_row_correlation(tune, tune_direct),
    )
    return Response40Build(arrays=arrays, metadata=metadata)


def write_response40(
    destination: Path,
    metadata_destination: Path,
    build: Response40Build,
) -> None:
    """Persist response40 arrays and metadata."""
    write_deterministic_npz(destination, **build.arrays)
    write_bytes_atomic(metadata_destination, model_json_bytes(build.metadata))
