"""Predict held-out perturbation control state without hold-response access."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F
from viper.config import EmbedConfig

from rico.domain.control_programs import write_deterministic_npz
from rico.domain.control_state import (
    read_perturbation_split_order,
)
from rico.files import write_bytes_atomic
from rico.hashing import typed_array_sha256
from rico.serialization import model_json_bytes


class Ctrl19HoldoutConfig(EmbedConfig):
    device: Literal["cpu", "cuda"] = "cpu"
    clusters: int = Field(default=64, gt=1)
    hidden_width: int = Field(default=256, gt=0)
    hidden_depth: int = Field(default=2, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    epochs: int = Field(default=400, gt=0)
    learning_rate: float = Field(default=3.0e-4, gt=0.0)
    weight_decay: float = Field(default=1.0e-4, ge=0.0)
    cluster_whitening: bool = True
    whitening_ridge: float = Field(default=1.0e-4, gt=0.0)
    target_smoothing: float = Field(default=1.0e-3, ge=0.0, lt=1.0)
    seed: int = 0


class Ctrl19HoldoutMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    method: Literal["fit_k64_distribution_mlp"] = "fit_k64_distribution_mlp"
    query_source: Literal["family64"] = "family64"
    clusters: int = Field(gt=1)
    control_dimensions: int = Field(gt=0)
    query_dimensions: int = Field(gt=0)
    fit_rows: int = Field(gt=0)
    tune_rows: int = Field(gt=0)
    hold_rows: int = Field(gt=0)
    hold_response_rows_read: Literal[0] = 0
    cluster_whitening: bool = True
    selected_epoch: int = Field(ge=0)
    selected_tune_kl: float = Field(ge=0.0)
    array_sha256: dict[str, str]


@dataclass(frozen=True)
class Ctrl19HoldoutBuild:
    arrays: dict[str, np.ndarray]
    metadata: Ctrl19HoldoutMetadata


class _DistributionMLP(nn.Module):
    def __init__(self, input_width: int, config: Ctrl19HoldoutConfig) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = input_width
        for _ in range(config.hidden_depth):
            layers.extend(
                (
                    nn.Linear(width, config.hidden_width),
                    nn.SiLU(),
                    nn.LayerNorm(config.hidden_width),
                    nn.Dropout(config.dropout),
                )
            )
            width = config.hidden_width
        layers.append(nn.Linear(width, config.clusters))
        self.layers = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


def _mean_ctrl19_by_perturbation(
    path: Path,
    fit: tuple[str, ...],  # n_perts_fit
    tune: tuple[str, ...],  # n_perts_tune
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        coefficients = np.asarray(
            archive["coefficients"], dtype=np.float32
        )  # n_cells x perts
        labels = np.asarray(archive["perturbation_labels"]).astype(
            str
        )  # n_cells x perts
        split_labels = np.asarray(archive["split_labels"]).astype(
            str
        )  # n_cells x perts
    if coefficients.ndim != 2 or coefficients.shape[1] == 0:
        raise ValueError("control-state coefficients must be a nonempty matrix")

    ordered_keys = (
        tuple(("fit", value) for value in fit)
        + tuple(
            ("tune", value)
            for value in tune  # tuple with n_perts fit+tune, x[0] = "fit" | "tune", x[1] = pert label
        )
    )
    key_to_index = {
        key: index for index, key in enumerate(ordered_keys)
    }  # dict.key = ordered_keys.val, dict.val = ordered_keys.index ( enumerate )
    selected_rows: list[int] = []
    group_indices: list[int] = []
    for row, (split, perturbation) in enumerate(
        zip(split_labels, labels, strict=True)
    ):  # tuple[int, tuple[("fit", APOE)]]
        index = key_to_index.get((str(split), str(perturbation)))
        if index is not None:
            selected_rows.append(row)
            group_indices.append(index)
    groups = np.asarray(group_indices, dtype=np.int64)
    sums = np.zeros((len(ordered_keys), coefficients.shape[1]), dtype=np.float64)
    np.add.at(sums, groups, coefficients[np.asarray(selected_rows, dtype=np.int64)])
    counts = np.bincount(groups, minlength=len(ordered_keys))
    if np.any(counts == 0):
        missing = [ordered_keys[index] for index in np.flatnonzero(counts == 0)]
        raise ValueError(f"control state lacks perturbations: {missing[:8]}")
    means = (sums / counts[:, None]).astype(np.float32)
    return (means[: len(fit)], means[len(fit) :])


def _load_family64(
    path: Path,
    fit: tuple[str, ...],
    tune: tuple[str, ...],
    hold: tuple[str, ...],
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as archive:
        label_keys = {
            "fit": "perts_fit",
            "tune": "perts_tune",
            "hold": "perts_hold" if "perts_hold" in archive else "perts_hold_proxy",
        }
        expected = {"fit": fit, "tune": tune, "hold": hold}
        for split, key in label_keys.items():
            labels = tuple(np.asarray(archive[key]).astype(str).tolist())
            if labels != expected[split]:
                raise ValueError(f"family64 {split} perturbation order changed")
        values = {
            "fit": np.asarray(archive["family64_fit"], dtype=np.float32),
            "tune": np.asarray(archive["family64_tune"], dtype=np.float32),
            "hold": np.asarray(archive["family64_hold_proxy"], dtype=np.float32),
        }
    widths = {array.shape[1] for array in values.values() if array.ndim == 2}
    if len(widths) != 1 or any(
        not np.isfinite(array).all() for array in values.values()
    ):
        raise ValueError("family64 split matrices must be finite and share one width")
    return values


def _cluster_targets(
    fit: np.ndarray,
    tune: np.ndarray,
    config: Ctrl19HoldoutConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Fit the control-state clustering on FIT cells and assign TUNE out of sample."""
    fit64 = np.asarray(fit, dtype=np.float64)
    tune64 = np.asarray(tune, dtype=np.float64)
    mean = fit64.mean(axis=0, keepdims=True)
    fit_centered = fit64 - mean
    tune_centered = tune64 - mean

    if config.cluster_whitening:
        denominator = max(fit64.shape[0] - 1, 1)
        covariance = fit_centered.T @ fit_centered / float(denominator)
        regularized = covariance + config.whitening_ridge * np.eye(
            covariance.shape[0],
            dtype=np.float64,
        )
        eigenvalues, eigenvectors = np.linalg.eigh(regularized)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]
        transform = eigenvectors @ np.diag(
            1.0 / np.sqrt(np.maximum(eigenvalues, 1.0e-12))
        )
        fit_clustered = fit_centered @ transform
        tune_clustered = tune_centered @ transform
    else:
        transform = np.eye(fit_centered.shape[1], dtype=np.float64)
        fit_clustered = fit_centered
        tune_clustered = tune_centered

    clustering = KMeans(
        n_clusters=config.clusters,
        n_init=cast(Any, 20),
        max_iter=300,
        random_state=config.seed,
        algorithm="lloyd",
    ).fit(fit_clustered)

    fit_labels_raw = clustering.labels_
    if fit_labels_raw is None:
        raise RuntimeError("KMeans did not produce FIT control-state labels")
    fit_labels = fit_labels_raw.astype(np.int64)
    tune_labels = clustering.predict(tune_clustered).astype(np.int64)

    def smoothed_targets(labels: np.ndarray) -> np.ndarray:
        targets = np.full(
            (labels.size, config.clusters),
            config.target_smoothing / config.clusters,
            dtype=np.float32,
        )
        targets[np.arange(labels.size), labels] += 1.0 - config.target_smoothing
        return targets

    fit_targets = smoothed_targets(fit_labels)
    tune_targets = smoothed_targets(tune_labels)

    global_fit_mean = fit64.mean(axis=0)
    decoder = np.stack(
        [
            fit64[fit_labels == cluster].mean(axis=0)
            if np.any(fit_labels == cluster)
            else global_fit_mean
            for cluster in range(config.clusters)
        ],
        axis=0,
    ).astype(np.float32)

    fitted = {
        "whiten_mean": mean.astype(np.float32),
        "whiten_transform": transform.astype(np.float32),
        "kmeans_centers": clustering.cluster_centers_.astype(np.float32),
        "cluster_decoder": decoder,
        "cluster_labels_fit": fit_labels,
        "cluster_labels_tune": tune_labels,
    }
    return fit_targets, tune_targets, decoder, fitted


def _fit_distribution_mlp(
    features: dict[str, np.ndarray],
    target_fit: np.ndarray,
    target_tune: np.ndarray,
    config: Ctrl19HoldoutConfig,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int, float]:
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    model = _DistributionMLP(features["fit"].shape[1], config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    fit_x = torch.as_tensor(features["fit"], device=device)
    tune_x = torch.as_tensor(features["tune"], device=device)
    fit_target = torch.as_tensor(target_fit, device=device)
    tune_target = torch.as_tensor(target_tune, device=device)
    best_epoch = 0
    best_tune = float("inf")
    best_state: dict[str, torch.Tensor] = {}
    for epoch in range(config.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.kl_div(
            F.log_softmax(model(fit_x), dim=1),
            fit_target,
            reduction="batchmean",
        )
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            tune_loss = F.kl_div(
                F.log_softmax(model(tune_x), dim=1),
                tune_target,
                reduction="batchmean",
            )
        value = float(tune_loss.detach().cpu())
        if value < best_tune:
            best_epoch = epoch
            best_tune = value
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
    if not best_state:
        raise ValueError("ctrl19 holdout MLP did not select a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    probabilities: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for split, matrix in features.items():
            logits = model(torch.as_tensor(matrix, device=device))
            probabilities[split] = (
                torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32)
            )
    weights = {f"mlp.{name}": tensor.numpy() for name, tensor in best_state.items()}
    return probabilities, weights, best_epoch, best_tune


def build_ctrl19_holdout(
    *,
    control_state: Path,
    perturbation_splits: Path,
    family64: Path,
    config: Ctrl19HoldoutConfig,
) -> Ctrl19HoldoutBuild:
    splits = read_perturbation_split_order(perturbation_splits)
    ctrl_fit, ctrl_tune = _mean_ctrl19_by_perturbation(
        control_state, splits.fit, splits.tune
    )  # n_perts_fit x 20D, n_perts_tune x 20D, 1 x n_cells

    path = control_state
    with np.load(path, allow_pickle=False) as archive:
        coefficients = np.asarray(
            archive["coefficients"], dtype=np.float32
        )  # n_cells x 20
        labels = np.asarray(archive["perturbation_labels"]).astype(str)  # n_cells
        split_labels = np.asarray(archive["split_labels"]).astype(str)  # n_cells

    fit_indices = np.where(split_labels == "fit")[0]
    fit_cell_coeffs = coefficients[fit_indices]
    fit_cell_pert_names = labels[fit_indices]

    tune_indices = np.where(split_labels == "tune")[0]
    tune_cell_coeffs = coefficients[tune_indices]
    tune_cell_pert_names = labels[tune_indices]

    features = _load_family64(family64, splits.fit, splits.tune, splits.hold)
    target_fit, target_tune, decoder, fitted = _cluster_targets(
        fit_cell_coeffs, tune_cell_coeffs, config
    )

    assert len(splits.fit) == ctrl_fit.shape[0] == features["fit"].shape[0]
    fit_pert_names = [label for label in splits.fit]
    target_fit_by_pert = np.zeros((len(splits.fit), target_fit.shape[1]))
    assert target_fit_by_pert.shape == (len(splits.fit), config.clusters)

    for i, name in enumerate(fit_pert_names):
        pert_cell_indices = np.where(fit_cell_pert_names == name)[0]
        pert_cell_cnt = len(pert_cell_indices)
        imputed_cluster_prop = target_fit[pert_cell_indices].sum(axis=0) / pert_cell_cnt
        target_fit_by_pert[i] = imputed_cluster_prop

    tune_pert_names = [label for label in splits.tune]
    target_tune_by_pert = np.zeros((len(splits.tune), target_fit.shape[1]))
    assert target_tune_by_pert.shape == (len(splits.tune), config.clusters)

    for i, name in enumerate(tune_pert_names):
        pert_cell_indices = np.where(tune_cell_pert_names == name)[0]
        pert_cell_cnt = len(pert_cell_indices)
        imputed_cluster_prop = (
            target_tune[pert_cell_indices].sum(axis=0) / pert_cell_cnt
        )
        target_tune_by_pert[i] = imputed_cluster_prop

    probabilities, weights, selected_epoch, selected_tune = _fit_distribution_mlp(
        features, target_fit_by_pert, target_tune_by_pert, config
    )
    ctrl19 = {
        split: np.asarray(probabilities[split] @ decoder, dtype=np.float32)
        for split in ("fit", "tune", "hold")
    }
    arrays = {
        "perts_fit": np.asarray(splits.fit, dtype=str),
        "perts_tune": np.asarray(splits.tune, dtype=str),
        "perts_hold": np.asarray(splits.hold, dtype=str),
        "ctrl19_fit": ctrl_fit,
        "ctrl19_tune": ctrl_tune,
        "ctrl19_hold": ctrl19["hold"],
        "cluster_probability_fit": probabilities["fit"],
        "cluster_probability_tune": probabilities["tune"],
        "cluster_probability_hold": probabilities["hold"],
        "cell_cluster_target_fit": target_fit,
        "cell_cluster_target_tune": target_tune,
        **fitted,
        **weights,
    }
    metadata = Ctrl19HoldoutMetadata(
        clusters=config.clusters,
        control_dimensions=ctrl_fit.shape[1],
        query_dimensions=features["fit"].shape[1],
        fit_rows=len(splits.fit),
        tune_rows=len(splits.tune),
        hold_rows=len(splits.hold),
        cluster_whitening=config.cluster_whitening,
        selected_epoch=selected_epoch,
        selected_tune_kl=selected_tune,
        array_sha256={
            name: typed_array_sha256(value) for name, value in arrays.items()
        },
    )
    return Ctrl19HoldoutBuild(arrays=arrays, metadata=metadata)


def write_ctrl19_holdout(
    artifact: Path,
    metadata: Path,
    result: Ctrl19HoldoutBuild,
) -> None:
    write_deterministic_npz(artifact, **result.arrays)
    write_bytes_atomic(metadata, model_json_bytes(result.metadata))
