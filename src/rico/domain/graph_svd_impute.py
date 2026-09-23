"""Graph-assisted imputation of the frozen direct-SVD64 descriptor block."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

from rico.domain.graph_refine import (
    family64_full_matrix,
    graph_candidates,
    split_indices,
)
from rico.identifiers import GeneCatalog
from rico.types import RefitScope


RELATION_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "ppi": (1.0, 0.0, 0.0),
    "grn_forward": (0.0, 1.0, 0.0),
    "grn_reverse": (0.0, 0.0, 1.0),
    "grn_symmetric": (0.0, 1.0, 1.0),
    "ppi_grn_half": (1.0, 0.5, 0.5),
    "all_equal": (1.0, 1.0, 1.0),
}


def _row_correlation(
    prediction: torch.Tensor,
    truth: torch.Tensor,
) -> torch.Tensor:
    pred = prediction - prediction.mean(dim=1, keepdim=True)
    true = truth - truth.mean(dim=1, keepdim=True)
    return functional.cosine_similarity(pred, true, dim=1)


def frozen_descriptor_blocks(
    path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Read the frozen 192D descriptors and ordered perturbation axes."""
    with np.load(path, allow_pickle=False) as archive:
        feature = {
            "fit": np.asarray(archive["feature_fit"], dtype=np.float32),
            "tune": np.asarray(archive["feature_tune"], dtype=np.float32),
            "hold": np.asarray(archive["feature_hold_proxy"], dtype=np.float32),
        }
        labels = {
            "fit": np.asarray(archive["perts_fit"]).astype(str),
            "tune": np.asarray(archive["perts_tune"]).astype(str),
            "hold": np.asarray(archive["perts_hold"]).astype(str),
        }
    for split in ("fit", "tune", "hold"):
        if feature[split].ndim != 2 or feature[split].shape[1] != 192:
            raise ValueError(f"frozen {split} descriptor is not 192D")
    return feature, labels


def _soft_knn(
    train_family: np.ndarray,
    query_family: np.ndarray,
    train_values: np.ndarray,
    *,
    k: int,
    temperature: float,
) -> np.ndarray:
    """Predict standardized SVD coordinates by Family64 cosine retrieval."""
    fit_mean = train_family.mean(axis=0, keepdims=True)
    fit_std = np.maximum(train_family.std(axis=0, keepdims=True), 1.0e-6)
    train = (train_family - fit_mean) / fit_std
    query = (query_family - fit_mean) / fit_std
    train = train / np.maximum(np.linalg.norm(train, axis=1, keepdims=True), 1.0e-8)
    query = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1.0e-8)
    similarity = query @ train.T
    k_eff = min(k, train.shape[0])
    indices = np.argpartition(-similarity, kth=k_eff - 1, axis=1)[:, :k_eff]
    selected = np.take_along_axis(similarity, indices, axis=1)
    logits = selected / float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.einsum("nk,nkd->nd", weights, train_values[indices]).astype(np.float32)


def fit_only_proxy_initialization(
    *,
    feature: dict[str, np.ndarray],
    raw_family: dict[str, np.ndarray],
    k: int,
    temperature: float,
) -> dict[str, np.ndarray]:
    """Construct fake-deployment TUNE/HOLD SVD proxies using FIT only."""
    fit_svd = feature["fit"][:, 64:128]
    return {
        "fit": fit_svd.copy(),
        "tune": _soft_knn(
            raw_family["fit"],
            raw_family["tune"],
            fit_svd,
            k=k,
            temperature=temperature,
        ),
        "hold": _soft_knn(
            raw_family["fit"],
            raw_family["hold"],
            fit_svd,
            k=k,
            temperature=temperature,
        ),
    }


def relation_weights(
    edge_features: torch.Tensor,
    relation: str,
) -> torch.Tensor:
    """Collapse PPI/forward/reverse edge channels into normalized neighbor weights."""
    if relation not in RELATION_WEIGHTS:
        raise ValueError(f"unknown graph relation mixture: {relation}")
    mix = torch.as_tensor(
        RELATION_WEIGHTS[relation],
        device=edge_features.device,
        dtype=edge_features.dtype,
    )
    score = (edge_features * mix).sum(dim=-1).clamp_min(0.0)
    row_sum = score.sum(dim=1, keepdim=True)
    uniform = torch.full_like(score, 1.0 / float(score.shape[1]))
    return torch.where(row_sum > 1.0e-8, score / row_sum.clamp_min(1.0e-8), uniform)


def propagate(
    initial: torch.Tensor,
    *,
    known_mask: torch.Tensor,
    neighbors: torch.Tensor,
    weights: torch.Tensor,
    steps: int,
    alpha: float,
) -> torch.Tensor:
    """Clamp observed SVD labels and blend graph propagation into unknown proxies."""
    if steps < 1:
        raise ValueError("graph propagation steps must be positive")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("graph alpha must lie in [0, 1]")
    state = initial.clone()
    observed = initial.clone()
    for _ in range(steps):
        message = (weights[..., None] * state[neighbors]).sum(dim=1)
        candidate = (1.0 - float(alpha)) * initial + float(alpha) * message
        state = torch.where(known_mask[:, None], observed, candidate)
    return state


def full_graph_state(
    *,
    catalog: GeneCatalog,
    split_ids: dict[str, np.ndarray],
    split_values: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Scatter split SVD rows onto the canonical graph node axis."""
    indices = split_indices(catalog, split_ids, device)
    width = int(split_values["fit"].shape[1])
    state = torch.zeros(
        (len(catalog.genes), width),
        device=device,
        dtype=torch.float32,
    )
    for split in ("fit", "tune", "hold"):
        values = torch.as_tensor(
            split_values[split],
            device=device,
            dtype=torch.float32,
        )
        state[indices[split]] = values
    return state, indices


def tune_graph_policy(
    *,
    feature: dict[str, np.ndarray],
    catalog: GeneCatalog,
    split_ids: dict[str, np.ndarray],
    raw_family: dict[str, np.ndarray],
    neighbors: torch.Tensor,
    edge_features: torch.Tensor,
    relation_candidates: tuple[str, ...],
    step_candidates: tuple[int, ...],
    alpha_candidates: tuple[float, ...],
    knn_k: int,
    knn_temperature: float,
    device: torch.device,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Select graph policy on TUNE while pretending only FIT SVD labels are observed."""
    proxy = fit_only_proxy_initialization(
        feature=feature,
        raw_family=raw_family,
        k=knn_k,
        temperature=knn_temperature,
    )
    initial, indices = full_graph_state(
        catalog=catalog,
        split_ids=split_ids,
        split_values=proxy,
        device=device,
    )
    known = torch.zeros(len(catalog.genes), device=device, dtype=torch.bool)
    known[indices["fit"]] = True
    tune_truth = torch.as_tensor(
        feature["tune"][:, 64:128],
        device=device,
        dtype=torch.float32,
    )

    history: list[dict[str, object]] = []
    best: dict[str, object] | None = None
    best_score = float("-inf")
    for relation in relation_candidates:
        weights = relation_weights(edge_features, relation)
        for steps in step_candidates:
            for alpha in alpha_candidates:
                propagated = propagate(
                    initial,
                    known_mask=known,
                    neighbors=neighbors,
                    weights=weights,
                    steps=steps,
                    alpha=alpha,
                )
                score = float(
                    _row_correlation(
                        propagated[indices["tune"]],
                        tune_truth,
                    ).mean().detach().cpu()
                )
                row = {
                    "relation": relation,
                    "steps": int(steps),
                    "alpha": float(alpha),
                    "tune_svd_row_correlation": score,
                }
                history.append(row)
                if score > best_score:
                    best_score = score
                    best = dict(row)
    if best is None:
        raise RuntimeError("graph policy search produced no candidate")
    return best, history


def apply_graph_policy_to_hold(
    *,
    feature: dict[str, np.ndarray],
    catalog: GeneCatalog,
    split_ids: dict[str, np.ndarray],
    raw_family: dict[str, np.ndarray],
    neighbors: torch.Tensor,
    edge_features: torch.Tensor,
    policy: dict[str, object],
    device: torch.device,
    refit_scope: RefitScope = "fit_and_tune",
    knn_k: int = 16,
    knn_temperature: float = 0.18,
) -> np.ndarray:
    """Apply one TUNE-selected graph policy under the configured refit scope."""
    if refit_scope == "fit_only":
        split_values = fit_only_proxy_initialization(
            feature=feature,
            raw_family=raw_family,
            k=knn_k,
            temperature=knn_temperature,
        )
        known_splits = ("fit",)
    else:
        split_values = {
            "fit": feature["fit"][:, 64:128],
            "tune": feature["tune"][:, 64:128],
            "hold": feature["hold"][:, 64:128],
        }
        known_splits = ("fit", "tune")
    initial, indices = full_graph_state(
        catalog=catalog,
        split_ids=split_ids,
        split_values=split_values,
        device=device,
    )
    known = torch.zeros(len(catalog.genes), device=device, dtype=torch.bool)
    for split in known_splits:
        known[indices[split]] = True
    weights = relation_weights(edge_features, str(policy["relation"]))
    propagated = propagate(
        initial,
        known_mask=known,
        neighbors=neighbors,
        weights=weights,
        steps=int(policy["steps"]),
        alpha=float(policy["alpha"]),
    )
    return (
        propagated[indices["hold"]]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )


def build_imputed_descriptors(
    frozen_descriptor_path: Path,
    hold_svd: np.ndarray,
) -> dict[str, np.ndarray]:
    """Replace only HOLD columns 64:128 and keep every other frozen value exact."""
    feature, labels = frozen_descriptor_blocks(frozen_descriptor_path)
    if hold_svd.shape != (feature["hold"].shape[0], 64):
        raise ValueError("graph-imputed HOLD SVD dimensions differ from frozen descriptor")
    hold = feature["hold"].copy()
    hold[:, 64:128] = hold_svd
    return {
        "feature_fit": feature["fit"],
        "feature_tune": feature["tune"],
        "feature_hold_proxy": hold,
        "perts_fit": labels["fit"],
        "perts_tune": labels["tune"],
        "perts_hold": labels["hold"],
    }
