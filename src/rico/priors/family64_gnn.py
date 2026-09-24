"""Train a fast graph-convolutional family64 replacement."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import Field
from torch import nn

from rico.hashing import array_bytes_sha256
from rico.identifiers import GeneCatalog
from rico.priors.family64 import (
    Family64Build,
    Family64Metadata,
    PriorBuild,
    PriorBuildConfig,
    _catalog_label_map,
    _direct_svd64_coefficient_targets,
    _load_coefficient_targets,
    _load_split_identities,
    _mean_row_correlation,
)

GrnSource = Literal["joung", "curated", "union"]
GraphDevice = Literal["auto", "cpu", "cuda", "mps"]


class Family64GNNConfig(PriorBuildConfig):
    """Configure the simplified graph-convolutional family64 producer."""

    dimensions: int = Field(
        default=64,
        gt=0,
        description="Number of response-SVD target coordinates predicted by the encoder.",
    )
    source_names: tuple[str, ...] = Field(
        default=(
            "gene_family",
            "protein_domains",
            "subcellular",
            "corum",
            "pathway_hallmark",
            "ppi_spectral",
            "joung_tfatlas",
        ),
        min_length=1,
        description="Ordered non-GRN prior blocks used as node input features.",
    )
    input_projection_dim: int = Field(
        default=256,
        gt=0,
        description="Deterministic random-projection width before graph aggregation.",
    )
    hidden_dims: tuple[int, ...] = Field(
        default=(256,),
        min_length=1,
        description="Hidden widths for the trained graph-readout MLP.",
    )
    dropout: float = Field(
        default=0.05,
        ge=0.0,
        lt=1.0,
        description="Dropout rate used by the graph-readout MLP.",
    )
    learning_rate: float = Field(
        default=1.0e-3,
        gt=0.0,
        description="AdamW learning rate for the graph-readout MLP.",
    )
    weight_decay: float = Field(
        default=1.0e-4,
        ge=0.0,
        description="AdamW weight-decay penalty.",
    )
    max_epochs: int = Field(
        default=80,
        gt=0,
        description="Maximum fit-partition training epochs.",
    )
    patience: int = Field(
        default=12,
        gt=0,
        description="Tune-correlation early stopping patience in epochs.",
    )
    cosine_loss_weight: float = Field(
        default=0.25,
        ge=0.0,
        description="Cosine-similarity loss weight added to MSE.",
    )
    multiplex_beta: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Relative weight assigned to directed GRN channels.",
    )
    graph_top_k: int = Field(
        default=64,
        gt=0,
        description="Maximum outgoing neighbors retained per graph channel.",
    )
    grn_source: GrnSource = Field(
        default="joung",
        description="Directed GRN source used by the graph-convolution channels.",
    )
    seed: int = Field(
        default=123461,
        description="Seed for random projection and MLP initialization.",
    )
    device: GraphDevice = Field(
        default="auto",
        description="Torch device for graph aggregation and MLP training.",
    )


@dataclass(frozen=True)
class Family64GNNBuild:
    """Carry a family64 artifact plus graph-encoder metadata."""

    family64: Family64Build
    graph_metadata: dict[str, object]


class _GraphReadout(nn.Module):
    """Map graph-aggregated node features to response-SVD coordinates."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: tuple[int, ...],
        dropout: float,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(previous, hidden))
            layers.append(nn.LayerNorm(hidden))
            layers.append(nn.GELU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            previous = hidden
        layers.append(nn.Linear(previous, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict response-SVD coordinates for each node row."""
        return self.network(features)


def assemble_family64_gnn(
    catalog: GeneCatalog,
    blocks: dict[str, PriorBuild],
    split_identity_path: Path,
    coefficient_targets_path: Path,
    config: Family64GNNConfig,
    *,
    curated_edges_path: Path | None = None,
) -> Family64GNNBuild:
    """Train one graph-convolutional encoder and emit the family64 split schema."""
    missing_sources = [name for name in config.source_names if name not in blocks]
    if missing_sources:
        raise ValueError(
            "family64 GNN is missing declared source blocks: "
            + ", ".join(missing_sources)
        )
    if "ppi_spectral" not in blocks:
        raise ValueError("family64 GNN requires ppi_spectral for graph construction")

    expected_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    labels, split_ids = _load_split_identities(catalog, split_identity_path)
    coefficients, coefficient_labels = _load_coefficient_targets(
        catalog, coefficient_targets_path
    )
    if coefficient_labels["fit"] != split_ids["fit"]:
        raise ValueError("fit coefficient rows differ from the frozen split identity")
    if coefficient_labels["tune"] != split_ids["tune"]:
        raise ValueError("tune coefficient rows differ from the frozen split identity")

    row_by_id = {hgnc_id: index for index, hgnc_id in enumerate(expected_ids)}
    split_indices = {
        split: np.asarray([row_by_id[hgnc_id] for hgnc_id in ids], dtype=np.int64)
        for split, ids in split_ids.items()
    }

    feature_blocks = {name: blocks[name] for name in config.source_names}
    full_features, widths = _full_source_matrix(expected_ids, feature_blocks)
    standardized = _standardize_full_features(full_features, split_indices["fit"])
    device = _resolve_device(config.device)
    deterministic_enabled = torch.are_deterministic_algorithms_enabled()
    deterministic_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    use_mps_warn_only = (
        device.type == "mps" and deterministic_enabled and not deterministic_warn_only
    )
    if use_mps_warn_only:
        torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        graph_features = _graph_convolution_features(
            catalog,
            standardized,
            blocks["ppi_spectral"].matrix,
            _select_grn_matrix(
                catalog,
                blocks,
                config.grn_source,
                curated_edges_path=curated_edges_path,
            ),
            config,
            device,
        )
        targets = _direct_svd64_coefficient_targets(
            {
                "fit": coefficients["fit"],
                "tune": coefficients["tune"],
                "hold_proxy": np.zeros(
                    (len(split_ids["hold_proxy"]), coefficients["fit"].shape[1]),
                    dtype=np.float32,
                ),
            },
            config.dimensions,
            whiten=True,
        )
        predictions = _train_graph_readout(
            graph_features,
            split_indices,
            targets,
            config,
            device,
        )
    finally:
        if use_mps_warn_only:
            torch.use_deterministic_algorithms(
                deterministic_enabled,
                warn_only=deterministic_warn_only,
            )
    family64 = Family64Build(
        features=predictions,
        hgnc_ids=split_ids,
        labels=labels,
        metadata=Family64Metadata(
            source_names=config.source_names,
            source_widths=widths,
            penalties={name: 1.0 for name in config.source_names},
            ridge_scale=config.learning_rate,
            target_mode="direct_whiten_svd64",
            split_hgnc_ids=split_ids,
            coefficient_width=coefficients["fit"].shape[1],
            dimensions=config.dimensions,
            tune_coefficient_row_correlation=_mean_row_correlation(
                predictions["tune"], targets["tune"]
            ),
            matrix_sha256_by_split={
                split: array_bytes_sha256(values)
                for split, values in predictions.items()
            },
        ),
    )
    return Family64GNNBuild(
        family64=family64,
        graph_metadata={
            "schema_version": 1,
            "encoder": "simplified_graph_convolution",
            "grn_source": config.grn_source,
            "multiplex_beta": config.multiplex_beta,
            "graph_top_k": config.graph_top_k,
            "input_projection_dim": config.input_projection_dim,
            "hidden_dims": list(config.hidden_dims),
            "max_epochs": config.max_epochs,
            "patience": config.patience,
            "seed": config.seed,
            "device": str(device),
        },
    )


def _full_source_matrix(
    expected_ids: tuple[str, ...],
    blocks: dict[str, PriorBuild],
) -> tuple[np.ndarray, dict[str, int]]:
    """Concatenate prior blocks in canonical catalog order."""
    parts: list[np.ndarray] = []
    widths: dict[str, int] = {}
    for name, block in blocks.items():
        if block.hgnc_ids != expected_ids:
            raise ValueError(f"{name} row axis differs from the GeneCatalog")
        values = np.asarray(block.matrix, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] != len(expected_ids):
            raise ValueError(f"{name} matrix has an invalid row dimension")
        widths[name] = values.shape[1]
        parts.append(values)
    return np.nan_to_num(np.concatenate(parts, axis=1)).astype(np.float32), widths


def _standardize_full_features(
    values: np.ndarray, fit_indices: np.ndarray
) -> np.ndarray:
    """Fit feature centering and scaling on fit rows only."""
    fit = values[fit_indices]
    mean = fit.mean(axis=0, keepdims=True)
    scale = fit.std(axis=0, keepdims=True)
    scale = np.where(scale > 1.0e-6, scale, 1.0)
    return np.nan_to_num((values - mean) / scale).astype(np.float32)


def _graph_convolution_features(
    catalog: GeneCatalog,
    standardized: np.ndarray,
    ppi_spectral: np.ndarray,
    grn_matrix: np.ndarray,
    config: Family64GNNConfig,
    device: torch.device,
) -> torch.Tensor:
    """Project node features and append one-hop graph-convolution messages."""
    projected = _random_projection(
        standardized,
        dimensions=config.input_projection_dim,
        seed=config.seed,
    )
    x = torch.from_numpy(projected).to(device=device, dtype=torch.float32)
    ppi = torch.from_numpy(ppi_spectral @ ppi_spectral.T).to(
        device=device, dtype=torch.float32
    )
    grn = torch.from_numpy(np.asarray(grn_matrix, dtype=np.float32)).to(
        device=device, dtype=torch.float32
    )
    if grn.shape != (len(catalog.genes), len(catalog.genes)):
        raise ValueError("selected GRN matrix must be square in GeneCatalog order")
    ppi = torch.clamp(ppi, min=0.0)
    grn = torch.clamp(grn, min=0.0)
    ppi_message = _row_normalized_topk(ppi, config.graph_top_k) @ x
    source_message = _row_normalized_topk(grn, config.graph_top_k) @ x
    sink_message = _row_normalized_topk(grn.t(), config.graph_top_k) @ x
    beta = float(config.multiplex_beta)
    features = torch.cat(
        (
            x,
            (1.0 - beta) * ppi_message,
            beta * source_message,
            beta * sink_message,
        ),
        dim=1,
    )
    if features.shape[0] != len(catalog.genes):
        raise ValueError("graph feature rows differ from the GeneCatalog")
    return features


def _random_projection(values: np.ndarray, *, dimensions: int, seed: int) -> np.ndarray:
    """Apply one deterministic Gaussian projection to standardized prior features."""
    rng = np.random.default_rng(seed)
    projection = rng.normal(
        loc=0.0,
        scale=1.0 / np.sqrt(float(dimensions)),
        size=(values.shape[1], dimensions),
    ).astype(np.float32)
    return (values @ projection).astype(np.float32)


def _row_normalized_topk(matrix: torch.Tensor, top_k: int) -> torch.Tensor:
    """Keep the strongest non-self neighbors and row-normalize them."""
    original_device = matrix.device
    values = matrix.detach().cpu() if matrix.device.type == "mps" else matrix.clone()
    values.fill_diagonal_(0.0)
    k = min(top_k, max(1, values.shape[1] - 1))
    top_values, top_indices = torch.topk(values, k=k, dim=1)
    pruned = torch.zeros_like(values)
    pruned.scatter_(1, top_indices, top_values)
    row_sum = pruned.sum(dim=1, keepdim=True)
    normalized = torch.where(
        row_sum > 0, pruned / torch.clamp(row_sum, min=1.0), pruned
    )
    return normalized.to(original_device)


def _train_graph_readout(
    graph_features: torch.Tensor,
    split_indices: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    config: Family64GNNConfig,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Train the graph readout on fit rows and early-stop on tune rows."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    model = _GraphReadout(
        input_dim=graph_features.shape[1],
        output_dim=config.dimensions,
        hidden_dims=config.hidden_dims,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    mse_loss = nn.MSELoss()
    fit_index = torch.from_numpy(split_indices["fit"]).to(
        device=device, dtype=torch.long
    )
    tune_index = torch.from_numpy(split_indices["tune"]).to(
        device=device, dtype=torch.long
    )
    fit_y = torch.from_numpy(targets["fit"]).to(device=device, dtype=torch.float32)
    tune_y = torch.from_numpy(targets["tune"]).to(device=device, dtype=torch.float32)

    best_tune = -1.0
    best_weights: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    for _epoch in range(config.max_epochs):
        model.train()
        optimizer.zero_grad()
        prediction = model(graph_features)
        fit_prediction = prediction.index_select(0, fit_index)
        loss = mse_loss(fit_prediction, fit_y)
        if config.cosine_loss_weight > 0.0:
            cosine = nn.functional.cosine_similarity(fit_prediction, fit_y, dim=1)
            loss = loss + config.cosine_loss_weight * (1.0 - cosine.mean())
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            tune_prediction = model(graph_features).index_select(0, tune_index)
            tune_score = (
                nn.functional.cosine_similarity(tune_prediction, tune_y, dim=1)
                .mean()
                .item()
            )
        if tune_score > best_tune:
            best_tune = tune_score
            best_weights = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()
    with torch.no_grad():
        all_predictions = (
            model(graph_features).detach().cpu().numpy().astype(np.float32)
        )
    return {
        split: all_predictions[indices].astype(np.float32)
        for split, indices in split_indices.items()
    }


def _select_grn_matrix(
    catalog: GeneCatalog,
    blocks: dict[str, PriorBuild],
    grn_source: GrnSource,
    *,
    curated_edges_path: Path | None,
) -> np.ndarray:
    """Return the selected directed GRN matrix in catalog row order."""
    if "joung_tfatlas" not in blocks:
        raise ValueError("family64 GNN requires joung_tfatlas for graph construction")
    joung = np.abs(blocks["joung_tfatlas"].matrix).astype(np.float32)
    if grn_source == "joung":
        return joung
    if curated_edges_path is None:
        raise ValueError("curated_grn_edges input is required for curated GRN modes")
    curated = _curated_edges_matrix(catalog, curated_edges_path)
    if grn_source == "curated":
        return curated
    if grn_source == "union":
        return np.maximum(joung, curated)
    raise ValueError(f"unsupported grn_source: {grn_source}")


def _curated_edges_matrix(catalog: GeneCatalog, edges_path: Path) -> np.ndarray:
    """Convert curated edge JSON into a directed adjacency matrix."""
    payload = json.loads(edges_path.read_text(encoding="utf-8"))
    edges = payload.get("edges")
    if not isinstance(edges, list):
        raise ValueError("curated GRN edge artifact must contain an edges list")
    label_map = _catalog_label_map(catalog)
    row_by_id = {gene.hgnc_id: index for index, gene in enumerate(catalog.genes)}
    matrix = np.zeros((len(catalog.genes), len(catalog.genes)), dtype=np.float32)
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("curated GRN edge entries must be objects")
        source_id = label_map.get(str(edge.get("source_gene", "")).casefold())
        target_id = label_map.get(str(edge.get("target_gene", "")).casefold())
        if source_id is None or target_id is None or source_id == target_id:
            continue
        matrix[row_by_id[source_id], row_by_id[target_id]] = 1.0
    return matrix


def _resolve_device(device: GraphDevice) -> torch.device:
    """Resolve one requested graph encoder device."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("cuda graph encoder requested but CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("mps graph encoder requested but MPS is unavailable")
    return torch.device(device)
