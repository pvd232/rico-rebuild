"""Asymmetric query-key-value retrieval for direct-SVD perturbation prediction.

This module is intentionally small-data oriented.  Queries are built from
deployable perturbation descriptors, while memory keys may retain richer FIT
response geometry.  A compact transformer fuses the cluster, response-proxy,
and biological-prior blocks.  Values live in a learned response-coordinate
manifold and are decoded through the frozen direct-SVD response basis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


BLOCK_WIDTH = 64


@dataclass(frozen=True, slots=True)
class QKVGraphConfig:
    """Hyperparameters for the compact asymmetric retrieval model."""

    d_model: int = 128
    nhead: int = 4
    transformer_layers: int = 2
    feedforward_dim: int = 256
    dropout: float = 0.10
    latent_dim: int = 128
    value_dim: int = 128
    temperature: float = 0.05
    topk: int = 960
    proxy_knn_k: int = 16
    proxy_temperature: float = 0.18
    retrieval_kl_weight: float = 1.0
    coefficient_weight: float = 1.0
    value_reconstruction_weight: float = 0.25


def _split_blocks(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split [cluster64 | svd64 | family64] descriptors into three tokens."""
    if features.ndim != 2 or features.shape[1] != 3 * BLOCK_WIDTH:
        raise ValueError("QKV graph model requires 192D cluster/SVD/family descriptors")
    return (
        features[:, :BLOCK_WIDTH],
        features[:, BLOCK_WIDTH : 2 * BLOCK_WIDTH],
        features[:, 2 * BLOCK_WIDTH :],
    )


class ModalityTransformerEncoder(nn.Module):
    """Fuse three perturbation modalities with a compact Transformer encoder."""

    def __init__(self, config: QKVGraphConfig) -> None:
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Linear(BLOCK_WIDTH, config.d_model) for _ in range(3)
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
            [projection(block) for projection, block in zip(self.projections, blocks, strict=True)],
            dim=1,
        )
        tokens = tokens + self.type_embedding
        cls = self.cls.expand(features.shape[0], -1, -1)
        encoded = self.transformer(torch.cat((cls, tokens), dim=1))
        return F.normalize(self.output(encoded[:, 0]), dim=1)


class AsymmetricQKVGraphModel(nn.Module):
    """Separate query/key encoders with a learned value manifold and blend gate."""

    def __init__(self, coefficient_dim: int, config: QKVGraphConfig) -> None:
        super().__init__()
        self.config = config
        self.query_encoder = ModalityTransformerEncoder(config)
        self.key_encoder = ModalityTransformerEncoder(config)
        self.value_encoder = nn.Sequential(
            nn.Linear(coefficient_dim, config.value_dim),
            nn.GELU(),
            nn.LayerNorm(config.value_dim),
            nn.Linear(config.value_dim, config.value_dim),
        )
        self.value_decoder = nn.Sequential(
            nn.LayerNorm(config.value_dim),
            nn.Linear(config.value_dim, coefficient_dim),
        )
        self.blend_gate = nn.Sequential(
            nn.Linear(config.latent_dim + 1, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def retrieval(
        self,
        query_features: torch.Tensor,
        key_features: torch.Tensor,
        *,
        mask_self: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return q, k, sparse attention weights, and maximum key similarity."""
        query = self.query_encoder(query_features)
        key = self.key_encoder(key_features)
        similarity = query @ key.T
        if mask_self:
            if query.shape[0] != key.shape[0]:
                raise ValueError("self masking requires equal query/key row counts")
            rows = torch.arange(query.shape[0], device=query.device)
            similarity[rows, rows] = -torch.inf
        selected = torch.topk(
            similarity,
            k=min(self.config.topk, similarity.shape[1]),
            dim=1,
        )
        selected_weights = torch.softmax(
            selected.values / self.config.temperature,
            dim=1,
        )
        weights = torch.zeros_like(similarity)
        weights.scatter_(1, selected.indices, selected_weights)
        max_similarity = selected.values[:, :1]
        return query, key, weights, max_similarity

    def forward(
        self,
        query_features: torch.Tensor,
        key_features: torch.Tensor,
        memory_coefficients: torch.Tensor,
        memory_gene_deltas: torch.Tensor,
        response_decoder: torch.Tensor,
        *,
        mask_self: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict gene deltas and response coefficients from FIT memory."""
        query, _, weights, max_similarity = self.retrieval(
            query_features,
            key_features,
            mask_self=mask_self,
        )
        raw_gene = weights @ memory_gene_deltas
        memory_values = self.value_encoder(memory_coefficients)
        retrieved_value = weights @ memory_values
        coefficient_prediction = self.value_decoder(retrieved_value)
        basis_gene = coefficient_prediction @ response_decoder.T
        blend = torch.sigmoid(self.blend_gate(torch.cat((query, max_similarity), dim=1)))
        prediction = (1.0 - blend) * raw_gene + blend * basis_gene
        return prediction, coefficient_prediction, weights


def _rowwise_correlation_loss(prediction: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    centered_prediction = prediction - prediction.mean(dim=1, keepdim=True)
    centered_truth = truth - truth.mean(dim=1, keepdim=True)
    correlation = F.cosine_similarity(centered_prediction, centered_truth, dim=1)
    return 1.0 - correlation.mean()


def qkv_training_loss(
    model: AsymmetricQKVGraphModel,
    *,
    query_features: torch.Tensor,
    key_features: torch.Tensor,
    coefficients: torch.Tensor,
    matched_deltas: torch.Tensor,
    response_decoder: torch.Tensor,
    config: QKVGraphConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Train leave-one-out retrieval, coefficient prediction, and the value manifold."""
    query, _, weights, _ = model.retrieval(
        query_features,
        key_features,
        mask_self=True,
    )
    del query

    normalized = F.normalize(coefficients, dim=1)
    utility = normalized @ normalized.T
    utility.fill_diagonal_(-torch.inf)
    selected = torch.topk(utility, k=min(config.topk, utility.shape[1]), dim=1)
    target_logits = torch.full_like(utility, -torch.inf)
    target_logits.scatter_(1, selected.indices, selected.values)
    target = torch.softmax(target_logits / config.temperature, dim=1)
    retrieval_kl = F.kl_div(
        torch.log(weights.clamp_min(1.0e-12)),
        target,
        reduction="batchmean",
    )

    value_memory = model.value_encoder(coefficients)
    predicted_coefficients = model.value_decoder(weights @ value_memory)
    coefficient_loss = _rowwise_correlation_loss(predicted_coefficients, coefficients)

    reconstructed_coefficients = model.value_decoder(value_memory)
    value_reconstruction = (
        F.mse_loss(reconstructed_coefficients, coefficients)
        + _rowwise_correlation_loss(reconstructed_coefficients, coefficients)
    )

    # Keep the direct gene-space path present during training so the learned
    # value manifold cannot improve coefficient geometry while degrading readout.
    basis_gene = predicted_coefficients @ response_decoder.T
    raw_gene = weights @ matched_deltas
    gene_consistency = _rowwise_correlation_loss(
        0.5 * raw_gene + 0.5 * basis_gene,
        matched_deltas,
    )

    total = (
        config.retrieval_kl_weight * retrieval_kl
        + config.coefficient_weight * coefficient_loss
        + config.value_reconstruction_weight * value_reconstruction
        + 0.25 * gene_consistency
    )
    return total, {
        "retrieval_kl": retrieval_kl,
        "coefficient_loss": coefficient_loss,
        "value_reconstruction": value_reconstruction,
        "gene_consistency": gene_consistency,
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
    train = np.asarray(train_family, dtype=np.float32)
    query = np.asarray(query_family, dtype=np.float32)
    values = np.asarray(train_svd, dtype=np.float32)
    train_norm = train / np.maximum(np.linalg.norm(train, axis=1, keepdims=True), 1.0e-8)
    query_norm = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1.0e-8)
    similarity = query_norm @ train_norm.T
    if self_mask:
        if query.shape[0] != train.shape[0]:
            raise ValueError("self-masked proxy construction requires aligned FIT rows")
        similarity[np.arange(query.shape[0]), np.arange(train.shape[0])] = -np.inf
    k_eff = min(k, train.shape[0] - (1 if self_mask else 0))
    indices = np.argpartition(-similarity, kth=k_eff - 1, axis=1)[:, :k_eff]
    output = np.zeros((query.shape[0], values.shape[1]), dtype=np.float32)
    for row in range(query.shape[0]):
        chosen = indices[row]
        logits = similarity[row, chosen] / float(temperature)
        logits = logits - np.max(logits)
        weight = np.exp(logits)
        weight /= np.sum(weight)
        output[row] = np.sum(weight[:, None] * values[chosen], axis=0)
    return output


def build_proxy_query_descriptors(
    feature_fit: np.ndarray,
    feature_tune: np.ndarray,
    feature_hold: np.ndarray,
    *,
    config: QKVGraphConfig,
) -> dict[str, np.ndarray]:
    """Replace response-informed FIT/TUNE SVD blocks with deployable family-KNN proxies.

    HOLD already contains the deployable proxy generated by the descriptor stage,
    so it is passed through unchanged.
    """
    fit = np.asarray(feature_fit, dtype=np.float32)
    tune = np.asarray(feature_tune, dtype=np.float32)
    hold = np.asarray(feature_hold, dtype=np.float32)
    if any(value.ndim != 2 or value.shape[1] != 192 for value in (fit, tune, hold)):
        raise ValueError("proxy query construction requires aligned 192D descriptors")

    fit_family = fit[:, 128:192]
    fit_svd = fit[:, 64:128]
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
        tune[:, 128:192],
        fit_svd,
        k=config.proxy_knn_k,
        temperature=config.proxy_temperature,
        self_mask=False,
    )
    return {
        "fit": np.concatenate((fit[:, :64], proxy_fit_svd, fit[:, 128:]), axis=1).astype(np.float32),
        "tune": np.concatenate((tune[:, :64], proxy_tune_svd, tune[:, 128:]), axis=1).astype(np.float32),
        "hold": hold.copy(),
    }
