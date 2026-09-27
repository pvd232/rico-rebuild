"""Explicit training and inference controls for bounded validation-only searches."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from .objectives import LossWeights


class TrainingSettings(BaseModel):
    """Preserve original defaults while recording every optimization intervention."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    epochs: int = Field(default=180, ge=10, le=720)
    learning_rate: float = Field(default=0.0002, gt=0, le=0.01)
    weight_decay: float = Field(default=0.001, ge=0, le=1)
    training_temperature: float = Field(default=0.041, gt=0, le=2)
    hidden_dim: int = Field(default=384, ge=32, le=1024)
    latent_dim: int = Field(default=128, ge=16, le=512)
    mse_warmup_updates: int = Field(default=0, ge=0, le=360)


def scheduled_weights(
    weights: LossWeights, settings: TrainingSettings, epoch: int
) -> LossWeights:
    """Optionally ramp only MSE; the observed ledger uses the actual current weights."""
    if settings.mse_warmup_updates == 0:
        return weights
    factor = min(1.0, epoch / settings.mse_warmup_updates)
    return weights.model_copy(
        update={"matched_gene_mse": weights.matched_gene_mse * factor}
    )
