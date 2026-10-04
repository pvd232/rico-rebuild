"""Asymmetric query-key retrieval over frozen direct-SVD descriptors.

Queries use deployable descriptors; keys use the richer FIT descriptors already
frozen by the successful direct-whitened pipeline. Values remain the canonical
FIT response coefficients and gene deltas, so this module changes retrieval
geometry only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn


BLOCK_WIDTH = 64
FEATURE_WIDTH = 3 * BLOCK_WIDTH


@dataclass(frozen=True, slots=True)
class QKVGraphConfig:
    """Hyperparameters for compact asymmetric retrieval."""

    d_model: int = 128
    nhead: int = 4
    transformer_layers: int = 2
    feedforward_dim: int = 256
    dropout: float = 0.10
    latent_dim: int = 128
    temperature: float = 0.05
    topk: int = 960
    proxy_knn_k: int = 16
    proxy_temperature: float = 0.18
    retrieval_kl_weight: float = 1.0
    coefficient_weight: float = 1.0


def _split_blocks(
    features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split [cluster64 | svd64 | family64] descriptors into three tokens."""
    if features.ndim != 2 or features.shape[1] != FEATURE_WIDTH:
        raise ValueError("QKV retrieval requires 192D cluster/SVD/family descriptors")
    return (
        features[:, :BLOCK_WIDTH],
        features[:, BLOCK_WIDTH : 2 * BLOCK_WIDTH],
        features[:, 2 * BLOCK_WIDTH :],
    )


class ModalityTransformerEncoder(nn.Module):
    """Fuse the three frozen descriptor blocks into one normalized embedding."""

    def __init__(self, config: QKVGraphConfig) -> None:
        super().__init__()
        self.projections = nn.ModuleList(
            [nn.Linear(BLOCK_WIDTH, config.d_model) for _ in range(3)]
        )
        self.type_embedding = nn.Parameter(torch.zeros(1, 3, config.d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, config.d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=config.transformer_layers,
            enable_nested_tensor=False,
        )
        self.output = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Linear(config.d_model, config.latent_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        blocks = _split_blocks(features)
        tokens = torch.stack(
            [
                projection(block)
                for projection, block in zip(
                    self.projections, blocks, strict=True
                )
            ],
            dim=1,
        )
        tokens = tokens + self.type_embedding
        cls = self.cls.expand(features.shape[0], -1, -1)
        encoded = self.transformer(torch.cat((cls, tokens), dim=1))
        return functional.normalize(self.output(encoded[:, 0]), dim=1)


class AsymmetricQKVRetriever(nn.Module):
    """Learn deployable queries separately from richer FIT memory keys."""

    def __init__(self, config: QKVGraphConfig) -> None:
        super().__init__()
        self.config = config
        self.query_encoder = ModalityTransformerEncoder(config)
        self.key_encoder = ModalityTransformerEncoder(config)

    def embeddings(
        self,
        query_features: torch.Tensor,
        key_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.query_encoder(query_features), self.key_encoder(key_features)

    def attention_from_embeddings(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        *,
        mask_self: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sparse dense-form attention and each query's best similarity."""
        similarity = query @ key.T
        if mask_self:
            if query.shape[0] != key.shape[0]:
                raise ValueError("self masking requires equal query/key row counts")
            rows = torch.arange(query.shape[0], device=query.device)
            similarity[rows, rows] = -torch.inf
        selected = torch.topk(
            similarity,
            k=min(
                self.config.topk,
                key.shape[0] - (1 if mask_self else 0),
            ),
            dim=1,
        )
        selected_weights = torch.softmax(
            selected.values / self.config.temperature,
            dim=1,
        )
        weights = torch.zeros_like(similarity)
        weights.scatter_(1, selected.indices, selected_weights)
        return weights, selected.values[:, :1]

    def retrieval(
        self,
        query_features: torch.Tensor,
        key_features: torch.Tensor,
        *,
        mask_self: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        query, key = self.embeddings(query_features, key_features)
        weights, max_similarity = self.attention_from_embeddings(
            query,
            key,
            mask_self=mask_self,
        )
        return query, key, weights, max_similarity


def _centered_l2(values: torch.Tensor) -> torch.Tensor:
    centered = values - values.mean(dim=1, keepdim=True)
    return functional.normalize(centered, dim=1)


def _row_correlation_loss(
    prediction: torch.Tensor,
    truth: torch.Tensor,
) -> torch.Tensor:
    correlation = functional.cosine_similarity(
        prediction - prediction.mean(dim=1, keepdim=True),
        truth - truth.mean(dim=1, keepdim=True),
        dim=1,
    )
    return 1.0 - correlation.mean()


def build_retrieval_target(
    coefficients: torch.Tensor,
    config: QKVGraphConfig,
) -> torch.Tensor:
    """Build the fixed coefficient-similarity retrieval target once."""
    utility = _centered_l2(coefficients) @ _centered_l2(coefficients).T
    utility.fill_diagonal_(-torch.inf)
    k_eff = min(config.topk, utility.shape[1] - 1)
    selected = torch.topk(utility, k=k_eff, dim=1)
    target_logits = torch.full_like(utility, -torch.inf)
    target_logits.scatter_(1, selected.indices, selected.values)
    return torch.softmax(target_logits / config.temperature, dim=1).detach()


def qkv_training_loss(
    model: AsymmetricQKVRetriever,
    *,
    query_features: torch.Tensor,
    key_features: torch.Tensor,
    coefficients: torch.Tensor,
    config: QKVGraphConfig,
    target: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Align deployable FIT queries to rich response-memory keys."""
    _, _, weights, _ = model.retrieval(
        query_features,
        key_features,
        mask_self=True,
    )
    if target is None:
        target = build_retrieval_target(coefficients, config)
    retrieval_kl = functional.kl_div(
        torch.log(weights.clamp_min(1.0e-12)),
        target,
        reduction="batchmean",
    )

    coefficient_prediction = weights @ coefficients
    coefficient_loss = _row_correlation_loss(
        coefficient_prediction,
        coefficients,
    )
    total = (
        config.retrieval_kl_weight * retrieval_kl
        + config.coefficient_weight * coefficient_loss
    )
    return total, {
        "retrieval_kl": retrieval_kl,
        "coefficient_loss": coefficient_loss,
    }


def _soft_knn_predict(
    train_family: np.ndarray,
    query_family: np.ndarray,
    train_svd: np.ndarray,
    *,
    k: int,
    temperature: float,
    self_mask: bool,
) -> np.ndarray:
    """Vectorized family-space KNN projection used to construct deployable queries."""
    train = np.asarray(train_family, dtype=np.float32)
    query = np.asarray(query_family, dtype=np.float32)
    values = np.asarray(train_svd, dtype=np.float32)
    train_norm = train / np.maximum(
        np.linalg.norm(train, axis=1, keepdims=True), 1.0e-8
    )
    query_norm = query / np.maximum(
        np.linalg.norm(query, axis=1, keepdims=True), 1.0e-8
    )
    similarity = query_norm @ train_norm.T
    if self_mask:
        if query.shape[0] != train.shape[0]:
            raise ValueError("self-masked proxy construction requires aligned FIT rows")
        similarity[np.arange(query.shape[0]), np.arange(train.shape[0])] = -np.inf

    k_eff = min(k, train.shape[0] - (1 if self_mask else 0))
    indices = np.argpartition(-similarity, kth=k_eff - 1, axis=1)[:, :k_eff]
    chosen_similarity = np.take_along_axis(similarity, indices, axis=1)
    logits = chosen_similarity / float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    chosen_values = values[indices]
    return np.einsum("nk,nkd->nd", weights, chosen_values).astype(np.float32)


def build_proxy_query_descriptors(
    feature_fit: np.ndarray,
    feature_tune: np.ndarray,
    feature_hold: np.ndarray,
    *,
    config: QKVGraphConfig,
) -> dict[str, np.ndarray]:
    """Make FIT/TUNE queries obey the same information constraint as HOLD.

    The rich FIT/TUNE SVD block is replaced with a family64-KNN proxy. HOLD is
    already deployable and remains byte-identical.
    """
    fit = np.asarray(feature_fit, dtype=np.float32)
    tune = np.asarray(feature_tune, dtype=np.float32)
    hold = np.asarray(feature_hold, dtype=np.float32)
    if any(
        value.ndim != 2 or value.shape[1] != FEATURE_WIDTH
        for value in (fit, tune, hold)
    ):
        raise ValueError("proxy query construction requires aligned 192D descriptors")

    fit_family = fit[:, 2 * BLOCK_WIDTH :]
    fit_svd = fit[:, BLOCK_WIDTH : 2 * BLOCK_WIDTH]
    proxy_fit_svd = _soft_knn_predict(
        fit_family,
        fit_family,
        fit_svd,
        k=config.proxy_knn_k,
        temperature=config.proxy_temperature,
        self_mask=True,
    )
    proxy_tune_svd = _soft_knn_predict(
        fit_family,
        tune[:, 2 * BLOCK_WIDTH :],
        fit_svd,
        k=config.proxy_knn_k,
        temperature=config.proxy_temperature,
        self_mask=False,
    )
    return {
        "fit": np.concatenate(
            (fit[:, :BLOCK_WIDTH], proxy_fit_svd, fit[:, 2 * BLOCK_WIDTH :]),
            axis=1,
        ).astype(np.float32),
        "tune": np.concatenate(
            (
                tune[:, :BLOCK_WIDTH],
                proxy_tune_svd,
                tune[:, 2 * BLOCK_WIDTH :],
            ),
            axis=1,
        ).astype(np.float32),
        "hold": hold.copy(),
    }
