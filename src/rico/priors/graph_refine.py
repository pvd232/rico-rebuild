"""Perturbation-conditioned sparse graph refinement for response-informed priors."""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from pydantic import Field
from torch import nn
from viper.config import BuildConfig

from rico.identifiers import load_gene_catalog
from rico.priors.family64 import _project_family64_features, load_prior_build


class GraphRefineConfig(BuildConfig):
    """Configure sparse multi-relation graph attention over perturbation genes."""

    hidden_dim: int = Field(default=128, gt=0)
    heads: int = Field(default=4, gt=0)
    layers: int = Field(default=2, gt=0)
    neighbor_count: int = Field(default=64, gt=0)
    learning_rate: float = Field(default=3.0e-4, gt=0.0)
    weight_decay: float = Field(default=1.0e-4, ge=0.0)
    max_epochs: int = Field(default=160, gt=0)
    patience: int = Field(default=20, gt=0)
    cosine_loss_weight: float = Field(default=0.50, ge=0.0)
    seed: int = Field(default=123457, ge=0)
    device: str = Field(default="cuda")


@dataclass(frozen=True)
class GraphRefineBuild:
    """Carry graph-refined split features and metadata."""

    arrays: dict[str, np.ndarray]
    metadata: dict[str, object]


class SparseRelationAttentionLayer(nn.Module):
    """Attend over a fixed sparse candidate neighborhood with learned relation bias."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError("graph hidden width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.edge_bias = nn.Linear(3, heads, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.norm1 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
        self.norm2 = nn.LayerNorm(width)

    def forward(
        self,
        state: torch.Tensor,
        neighbors: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        count = state.shape[0]
        q = self.query(state).view(count, self.heads, self.head_width)
        k = self.key(state).view(count, self.heads, self.head_width)
        v = self.value(state).view(count, self.heads, self.head_width)
        neighbor_k = k[neighbors]
        neighbor_v = v[neighbors]
        logits = (
            q[:, None, :, :] * neighbor_k
        ).sum(dim=-1) / math.sqrt(float(self.head_width))
        logits = logits + self.edge_bias(edge_features)
        weights = torch.softmax(logits, dim=1)
        message = (weights[..., None] * neighbor_v).sum(dim=1).reshape(count, self.width)
        state = self.norm1(state + self.output(message))
        return self.norm2(state + self.ffn(state))


class GraphResponseRefiner(nn.Module):
    """Predict direct-SVD response coordinates from graph-conditioned Family64 rows."""

    def __init__(self, config: GraphRefineConfig, output_dim: int = 210) -> None:
        super().__init__()
        self.input = nn.Linear(64, config.hidden_dim)
        self.layers = nn.ModuleList(
            SparseRelationAttentionLayer(config.hidden_dim, config.heads)
            for _ in range(config.layers)
        )
        self.output = nn.Linear(config.hidden_dim, output_dim)

    def forward(
        self,
        features: torch.Tensor,
        neighbors: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = functional.gelu(self.input(features))
        for layer in self.layers:
            state = layer(state, neighbors, edge_features)
        return self.output(state), state


def _configure(seed: int) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _row_correlation(prediction: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    prediction = prediction - prediction.mean(dim=1, keepdim=True)
    truth = truth - truth.mean(dim=1, keepdim=True)
    return (
        (prediction * truth).sum(dim=1)
        / (prediction.norm(dim=1) * truth.norm(dim=1)).clamp_min(1.0e-8)
    )


def _read_family64(
    path: Path,
    catalog_ids: tuple[str, ...],
) -> tuple[
    torch.Tensor,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    with np.load(path, allow_pickle=False) as archive:
        split_features = {
            "fit": np.asarray(archive["family64_fit"], dtype=np.float32),
            "tune": np.asarray(archive["family64_tune"], dtype=np.float32),
            "hold_proxy": np.asarray(archive["family64_hold_proxy"], dtype=np.float32),
        }
        split_labels = {
            "fit": np.asarray(archive["perts_fit"]).astype(str),
            "tune": np.asarray(archive["perts_tune"]).astype(str),
            "hold_proxy": np.asarray(archive["perts_hold_proxy"]).astype(str),
        }
        split_ids = {
            "fit": np.asarray(archive["hgnc_ids_fit"]).astype(str),
            "tune": np.asarray(archive["hgnc_ids_tune"]).astype(str),
            "hold_proxy": np.asarray(archive["hgnc_ids_hold_proxy"]).astype(str),
        }
    row_by_id = {value: index for index, value in enumerate(catalog_ids)}
    full = np.zeros((len(catalog_ids), 64), dtype=np.float32)
    seen: set[str] = set()
    for split in ("fit", "tune", "hold_proxy"):
        if split_features[split].shape != (split_ids[split].size, 64):
            raise ValueError(f"{split} Family64 dimensions are invalid")
        for row, hgnc_id in enumerate(split_ids[split]):
            if hgnc_id in seen or hgnc_id not in row_by_id:
                raise ValueError("Family64 split HGNC identities do not form a partition")
            seen.add(hgnc_id)
            full[row_by_id[hgnc_id]] = split_features[split][row]
    if seen != set(catalog_ids):
        raise ValueError("Family64 does not cover the complete perturbation catalog")
    return torch.from_numpy(full), split_features, split_labels, split_ids


def _graph_candidates(
    ppi_features: np.ndarray,
    grn: np.ndarray,
    *,
    count: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    ppi = torch.as_tensor(ppi_features, device=device, dtype=torch.float32)
    ppi = functional.normalize(ppi, dim=1)
    ppi_similarity = torch.clamp(ppi @ ppi.T, min=0.0)
    grn_tensor = torch.as_tensor(np.abs(grn), device=device, dtype=torch.float32)
    if grn_tensor.shape != ppi_similarity.shape:
        raise ValueError("Joung regulatory matrix must align to perturbation gene graph")
    forward = grn_tensor / grn_tensor.amax(dim=1, keepdim=True).clamp_min(1.0e-8)
    reverse = grn_tensor.T / grn_tensor.T.amax(dim=1, keepdim=True).clamp_min(1.0e-8)
    ppi_similarity.fill_diagonal_(0.0)
    forward.fill_diagonal_(0.0)
    reverse.fill_diagonal_(0.0)
    candidate_score = torch.maximum(ppi_similarity, torch.maximum(forward, reverse))
    k = min(count, max(candidate_score.shape[1] - 1, 1))
    selected = torch.topk(candidate_score, k=k, dim=1)
    neighbors = selected.indices
    edge_features = torch.stack(
        (
            ppi_similarity.gather(1, neighbors),
            forward.gather(1, neighbors),
            reverse.gather(1, neighbors),
        ),
        dim=-1,
    )
    return neighbors, edge_features


def build_graph_refined_family64(
    *,
    gene_catalog: Path,
    family64: Path,
    ppi_spectral: Path,
    joung_tfatlas: Path,
    coefficient_targets: Path,
    config: GraphRefineConfig,
) -> GraphRefineBuild:
    """Fit a sparse perturbation-conditioned graph transformer on FIT coefficients."""
    _configure(config.seed)
    catalog = load_gene_catalog(gene_catalog)
    catalog_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    base, _, split_labels, split_ids = _read_family64(family64, catalog_ids)
    ppi = load_prior_build(ppi_spectral, catalog=catalog)
    joung = load_prior_build(joung_tfatlas, catalog=catalog)

    with np.load(coefficient_targets, allow_pickle=False) as archive:
        coefficient_fit = np.asarray(archive["coefficient_targets_fit"], dtype=np.float32)
        coefficient_tune = np.asarray(archive["coefficient_targets_tune"], dtype=np.float32)
        perts_fit = np.asarray(archive["perts_fit"]).astype(str)
        perts_tune = np.asarray(archive["perts_tune"]).astype(str)
    if not np.array_equal(perts_fit, split_labels["fit"]):
        raise ValueError("graph refiner FIT labels differ from direct-SVD coordinates")
    if not np.array_equal(perts_tune, split_labels["tune"]):
        raise ValueError("graph refiner TUNE labels differ from direct-SVD coordinates")

    index = {hgnc_id: row for row, hgnc_id in enumerate(catalog_ids)}
    fit_index = torch.as_tensor(
        [index[value] for value in split_ids["fit"]], dtype=torch.long
    )
    tune_index = torch.as_tensor(
        [index[value] for value in split_ids["tune"]], dtype=torch.long
    )
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("graph refiner requested CUDA but CUDA is unavailable")
    base = base.to(device)
    fit_index = fit_index.to(device)
    tune_index = tune_index.to(device)
    y_fit = torch.as_tensor(coefficient_fit, device=device)
    y_tune = torch.as_tensor(coefficient_tune, device=device)
    neighbors, edge_features = _graph_candidates(
        ppi.matrix,
        joung.matrix,
        count=config.neighbor_count,
        device=device,
    )

    model = GraphResponseRefiner(config, output_dim=coefficient_fit.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        fused=device.type == "cuda",
    )
    best_score = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        prediction, _ = model(base, neighbors, edge_features)
        fit_prediction = prediction[fit_index]
        mse = functional.mse_loss(fit_prediction, y_fit)
        cosine_loss = 1.0 - functional.cosine_similarity(
            fit_prediction, y_fit, dim=1
        ).mean()
        loss = mse + config.cosine_loss_weight * cosine_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            prediction, _ = model(base, neighbors, edge_features)
            tune_score = float(
                _row_correlation(prediction[tune_index], y_tune).mean().detach().cpu()
            )
        history.append(
            {
                "epoch": float(epoch),
                "loss": float(loss.detach().cpu()),
                "fit_mse": float(mse.detach().cpu()),
                "fit_cosine_loss": float(cosine_loss.detach().cpu()),
                "tune_coefficient_row_correlation": tune_score,
            }
        )
        if tune_score > best_score:
            best_score = tune_score
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    if best_state is None:
        raise RuntimeError("graph refiner produced no checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_prediction, _ = model(base, neighbors, edge_features)
    prediction_np = all_prediction.detach().cpu().numpy().astype(np.float32)

    predicted_by_split = {
        split: prediction_np[
            np.asarray([index[value] for value in split_ids[split]], dtype=np.int64)
        ]
        for split in ("fit", "tune", "hold_proxy")
    }
    projected = _project_family64_features(predicted_by_split, dimensions=64)
    arrays = {
        "family64_fit": projected["fit"],
        "family64_tune": projected["tune"],
        "family64_hold_proxy": projected["hold_proxy"],
        "perts_fit": split_labels["fit"],
        "perts_tune": split_labels["tune"],
        "perts_hold_proxy": split_labels["hold_proxy"],
        "hgnc_ids_fit": split_ids["fit"],
        "hgnc_ids_tune": split_ids["tune"],
        "hgnc_ids_hold_proxy": split_ids["hold_proxy"],
    }
    metadata: dict[str, object] = {
        "schema_version": 1,
        "method": "sparse_relation_graph_transformer",
        "fit_target_only": True,
        "neighbor_count": int(neighbors.shape[1]),
        "relations": ["ppi_cosine", "joung_forward", "joung_reverse"],
        "hidden_dim": config.hidden_dim,
        "heads": config.heads,
        "layers": config.layers,
        "selected_epoch": best_epoch,
        "selected_tune_coefficient_row_correlation": best_score,
        "history": history,
    }
    return GraphRefineBuild(arrays=arrays, metadata=metadata)
