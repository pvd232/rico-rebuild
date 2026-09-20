"""Build non-linear MLP-predicted biological priors and their deterministic 64D fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from rico.hashing import array_bytes_sha256
from rico.identifiers import GeneCatalog
from rico.priors.family64 import (
    Family64Build,
    Family64Metadata,
    PriorBuild,
    PriorBuildConfig,
    _family64_source_matrices,
    _load_coefficient_targets,
    _load_split_identities,
    _mean_row_correlation,
    _project_family64_features,
    _standardize_family64_sources,
)


class Family64MLPConfig(PriorBuildConfig):
    """Configure the non-linear MLP prior prediction and 64D projection."""

    dimensions: int = Field(
        default=64,
        gt=0,
        description="Number of deterministic singular-vector coordinates retained.",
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
        description="Ordered accepted prior blocks concatenated before reduction.",
    )
    hidden_dims: tuple[int, ...] = Field(
        default=(512, 256),
        min_length=1,
        description="Hidden layer widths for the MLP prior predictor.",
    )
    dropout: float = Field(
        default=0.10,
        ge=0.0,
        lt=1.0,
        description="Dropout rate applied across hidden layers.",
    )
    learning_rate: float = Field(
        default=1.0e-3,
        gt=0.0,
        description="Initial learning rate for AdamW optimization.",
    )
    weight_decay: float = Field(
        default=1.0e-4,
        ge=0.0,
        description="L2 weight decay penalty.",
    )
    max_epochs: int = Field(
        default=200,
        gt=0,
        description="Maximum training epochs on the fit partition.",
    )
    patience: int = Field(
        default=25,
        gt=0,
        description="Patience in epochs for early stopping on tune validation correlation.",
    )
    batch_size: int = Field(
        default=64,
        gt=0,
        description="Mini-batch size for gradient descent.",
    )
    cosine_loss_weight: float = Field(
        default=0.50,
        ge=0.0,
        description="Weight of cosine similarity loss relative to MSE.",
    )
    seed: int = Field(
        default=123457,
        description="Deterministic RNG seed for network initialization and training.",
    )
    device: str = Field(
        default="cuda" if torch.cuda.is_available() else "cpu",
        description="Target compute device for MLP training and inference.",
    )


class PriorMLPPredictor(nn.Module):
    """Deep non-linear MLP mapping biological prior features to response targets."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: tuple[int, ...] = (512, 256),
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project prior feature matrix to response targets."""
        return self.network(x)


def _train_mlp_prior_predictor(
    augmented: dict[str, np.ndarray],
    coefficients: dict[str, np.ndarray],
    config: Family64MLPConfig,
) -> dict[str, np.ndarray]:
    """Train MLP strictly on fit partition with early stopping on tune correlation."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    device = torch.device(
        config.device
        if torch.cuda.is_available() and config.device == "cuda"
        else "cpu"
    )

    fit_x_np = augmented["fit"]
    fit_y_np = coefficients["fit"]
    tune_x_np = augmented["tune"]
    tune_y_np = coefficients["tune"]

    input_dim = fit_x_np.shape[1]
    output_dim = fit_y_np.shape[1]

    model = PriorMLPPredictor(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dims=config.hidden_dims,
        dropout=config.dropout,
    ).to(device)

    dataset = TensorDataset(
        torch.from_numpy(fit_x_np).float(),
        torch.from_numpy(fit_y_np).float(),
    )
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.max_epochs, eta_min=1.0e-5
    )

    mse_loss_fn = nn.MSELoss()
    tune_x_tensor = torch.from_numpy(tune_x_np).float().to(device)
    tune_y_tensor = torch.from_numpy(tune_y_np).float().to(device)

    best_tune_corr = -1.0
    best_weights: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for _epoch in range(config.max_epochs):
        model.train()
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            preds = model(batch_x)
            mse = mse_loss_fn(preds, batch_y)

            if config.cosine_loss_weight > 0.0:
                cos = nn.functional.cosine_similarity(preds, batch_y, dim=1).mean()
                loss = mse + config.cosine_loss_weight * (1.0 - cos)
            else:
                loss = mse

            loss.backward()
            optimizer.step()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            tune_preds = model(tune_x_tensor)
            tune_corr = (
                nn.functional.cosine_similarity(tune_preds, tune_y_tensor, dim=1)
                .mean()
                .item()
            )

        if tune_corr > best_tune_corr:
            best_tune_corr = tune_corr
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()

    predictions: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for split, values in augmented.items():
            tensor = torch.from_numpy(values).float().to(device)
            preds = model(tensor).cpu().numpy().astype(np.float32)
            predictions[split] = preds

    return predictions


def assemble_family64_mlp(
    catalog: GeneCatalog,
    blocks: dict[str, PriorBuild],
    split_identity_path: Path,
    coefficient_targets_path: Path,
    config: Family64MLPConfig,
) -> Family64Build:
    """Train MLP prior predictor on fit coefficients and project 64D features."""
    if tuple(blocks) != config.source_names:
        raise ValueError("family64 blocks differ from the declared source order")

    expected_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    labels, split_ids = _load_split_identities(catalog, split_identity_path)
    coefficients, coefficient_labels = _load_coefficient_targets(
        catalog, coefficient_targets_path
    )
    if coefficient_labels["fit"] != split_ids["fit"]:
        raise ValueError("fit coefficient rows differ from the frozen split identity")
    if coefficient_labels["tune"] != split_ids["tune"]:
        raise ValueError("tune coefficient rows differ from the frozen split identity")

    raw, widths = _family64_source_matrices(expected_ids, blocks, split_ids)
    augmented = _standardize_family64_sources(raw)
    predicted = _train_mlp_prior_predictor(augmented, coefficients, config)
    features = _project_family64_features(predicted, config.dimensions)

    metadata = Family64Metadata(
        source_names=config.source_names,
        source_widths=widths,
        penalties={name: 1.0 for name in config.source_names},
        ridge_scale=config.learning_rate,
        split_hgnc_ids=split_ids,
        coefficient_width=coefficients["fit"].shape[1],
        dimensions=config.dimensions,
        tune_coefficient_row_correlation=_mean_row_correlation(
            predicted["tune"], coefficients["tune"]
        ),
        matrix_sha256_by_split={
            split: array_bytes_sha256(values) for split, values in features.items()
        },
    )
    return Family64Build(
        features=features,
        hgnc_ids=split_ids,
        labels=labels,
        metadata=metadata,
    )
