"""Recover and replay the exact control-fitted covariate transform."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
import torch
from pydantic import Field, model_validator

from rico.domain.control_programs import (
    CONTROL_RESIDUAL_COVARIATES,
    ControlProgramRecord,
    ControlResiduals,
    _ControlResidualSource,
)
from rico.hashing import sha256_bytes, typed_array_sha256
from rico.serialization import model_json_bytes


class ControlCovariateTransform(ControlProgramRecord):
    """Bind fitted control standardization to the retained regression and shifts."""

    covariates: tuple[str, ...] = CONTROL_RESIDUAL_COVARIATES
    means: tuple[float, float]
    scales: tuple[float, float]
    control_cell_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    control_gene_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    regression_coefficients_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    gene_shifts_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_residuals_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    replay_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    replay_max_abs_error: float = Field(ge=0.0)
    replay_exact: bool

    @model_validator(mode="after")
    def validate_transform(self) -> Self:
        if self.covariates != CONTROL_RESIDUAL_COVARIATES:
            raise ValueError("control transform covariate order changed")
        if not np.isfinite(self.means + self.scales).all() or min(self.scales) <= 0:
            raise ValueError("invalid control-fitted scaler")
        if self.replay_max_abs_error > 2e-6:
            raise ValueError("control residual replay exceeds tolerance")
        if self.replay_exact != (self.replay_sha256 == self.source_residuals_sha256):
            raise ValueError("control replay identity flag differs from its digests")
        return self


@dataclass(frozen=True)
class ControlAdjustmentBinding:
    """Bind the recovered scalers to the original, validated regression arrays."""

    transform: ControlCovariateTransform
    residuals: ControlResiduals

    def __post_init__(self) -> None:
        transform = self.transform
        metadata = self.residuals.metadata
        for field in (
            "control_cell_ids_sha256",
            "control_gene_ids_sha256",
            "regression_coefficients_sha256",
            "gene_shifts_sha256",
        ):
            if getattr(transform, field) != getattr(metadata, field):
                raise ValueError(f"control adjustment binding differs: {field}")
        if transform.source_residuals_sha256 != metadata.residuals_sha256:
            raise ValueError("control adjustment source residuals differ")

    @property
    def sha256(self) -> str:
        return sha256_bytes(model_json_bytes(self.transform))


def _fit_scaler(values: np.ndarray) -> tuple[float, float]:
    """Recover the mean and population scale using the original NaN policy."""
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    mean = np.nanmean(array)
    filled = np.where(np.isnan(array), mean, array)
    scale = np.nanstd(filled) + 1.0e-9
    if not np.isfinite([mean, scale]).all() or scale <= 0:
        raise ValueError("invalid control covariate standardization")
    return float(mean), float(scale)


def _standardize(values: np.ndarray, mean: float, scale: float) -> np.ndarray:
    """Apply stored control statistics to any eligible cells without refitting."""
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    center = np.float32(mean)
    filled = np.where(np.isnan(array), center, array)
    return ((filled - center) / np.float32(scale)).astype(np.float32)


@torch.no_grad()
def apply_control_adjustment(
    expression: np.ndarray,
    mito: np.ndarray,
    ieg_score: np.ndarray,
    means: tuple[float, float],
    scales: tuple[float, float],
    regression_coefficients: np.ndarray,
    gene_shifts: np.ndarray,
    *,
    device: str = "cpu",
) -> torch.Tensor:
    """Apply the original fitted regression and shifts without clipping new cells."""
    x = torch.as_tensor(expression, dtype=torch.float32, device=device)
    covariates = torch.stack(
        (
            torch.as_tensor(_standardize(mito, means[0], scales[0]), device=device),
            torch.as_tensor(
                _standardize(ieg_score, means[1], scales[1]), device=device
            ),
        ),
        dim=1,
    )
    design = torch.cat((covariates, torch.ones_like(covariates[:, :1])), dim=1)
    beta = torch.as_tensor(regression_coefficients, dtype=torch.float32, device=device)
    shifts = torch.as_tensor(gene_shifts, dtype=torch.float32, device=device)
    if (
        design.shape[0] != x.shape[0]
        or beta.shape != (3, x.shape[1])
        or shifts.shape != (x.shape[1],)
    ):
        raise ValueError("control adjustment axes differ from the fitted transform")
    residuals = torch.nan_to_num(x - design @ beta, nan=0.0, posinf=0.0, neginf=0.0)
    return residuals + shifts


def recover_control_covariate_transform(
    source: _ControlResidualSource, residuals: ControlResiduals
) -> ControlCovariateTransform:
    """Recover control-only scalers and reject a transform that cannot replay controls."""
    meta = residuals.metadata
    if (
        source.cell_ids_sha256 != meta.control_cell_ids_sha256
        or tuple(source.gene_ids) != tuple(residuals.gene_ids.tolist())
        or source.present_iegs != meta.immediate_early_genes_present
        or source.missing_iegs != meta.immediate_early_genes_missing
    ):
        raise ValueError("control transform inputs differ from the fitted artifact")
    mito_mean, mito_scale = _fit_scaler(source.mito)
    ieg_mean, ieg_scale = _fit_scaler(source.ieg_score)
    means = (mito_mean, ieg_mean)
    scales = (mito_scale, ieg_scale)
    replay = apply_control_adjustment(
        source.expression,
        source.mito,
        source.ieg_score,
        means,
        scales,
        residuals.regression_coefficients,
        residuals.gene_shifts,
    ).numpy()
    difference = float(np.max(np.abs(replay - residuals.residuals)))
    if not np.isfinite(difference) or difference > 2e-6:
        raise ValueError(f"original control residual replay failed: {difference}")
    digest = typed_array_sha256(replay)
    return ControlCovariateTransform(
        means=means,
        scales=scales,
        control_cell_ids_sha256=meta.control_cell_ids_sha256,
        control_gene_ids_sha256=meta.control_gene_ids_sha256,
        regression_coefficients_sha256=meta.regression_coefficients_sha256,
        gene_shifts_sha256=meta.gene_shifts_sha256,
        source_residuals_sha256=meta.residuals_sha256,
        replay_sha256=digest,
        replay_max_abs_error=difference,
        replay_exact=digest == meta.residuals_sha256,
    )
