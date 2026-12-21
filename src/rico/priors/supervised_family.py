"""FIT-only source-decomposable ridge coordinates for biological priors.

Input blocks share canonical gene rows. Observed FIT targets define the output
frame; no query outcomes enter centering, scaling or coefficient fitting.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from rico.domain.mil.serialization import tensor_sha256

# The control fit specifies relative penalties across three prior blocks.
# The main annotation fit supplies its own absolute ridge coefficient.
BASE_RIDGE = 100_000.0


def _validate_fit_inputs(
    blocks: Mapping[str, torch.Tensor | np.ndarray],
    rows: torch.Tensor,
    target: torch.Tensor,
    penalties: Mapping[str, float],
) -> None:
    """Require unique integer FIT rows, finite targets and positive block penalties."""
    if not blocks or set(blocks) != set(penalties):
        raise ValueError("Each prior block requires one ridge penalty")
    if target.ndim != 2 or rows.ndim != 1 or len(rows) != len(target):
        raise ValueError("FIT row and target dimensions differ")
    if rows.dtype not in (torch.int32, torch.int64):
        raise ValueError("FIT rows must be integer indices")
    if len(rows.unique()) != len(rows) or not torch.isfinite(target).all():
        raise ValueError("FIT rows must be unique and targets finite")
    if any(value <= 0 or not np.isfinite(value) for value in penalties.values()):
        raise ValueError("Ridge penalties must be finite and positive")


def fit_grouped(
    blocks: Mapping[str, torch.Tensor | np.ndarray],
    rows: torch.Tensor,
    target: torch.Tensor,
    penalties: Mapping[str, float],
    *,
    base_ridge: float = BASE_RIDGE,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, object]]:
    """Fit source contributions on FIT rows and apply the same transform to queries."""
    _validate_fit_inputs(blocks, rows, target, penalties)
    if not 0 < base_ridge < float("inf"):
        raise ValueError("Ridge penalty must be positive and finite")
    rows = rows.to(device=target.device, dtype=torch.long)
    tensors = []
    widths = {}
    for name, raw in blocks.items():
        v = torch.as_tensor(raw, device=target.device, dtype=torch.float64)
        if v.ndim != 2 or not torch.isfinite(v).all():
            raise ValueError("Prior blocks must be finite matrices")
        if rows.numel() == 0 or rows.min() < 0 or rows.max() >= len(v):
            raise ValueError("FIT rows fall outside the prior axis")
        if tensors and len(v) != len(tensors[0]):
            raise ValueError("Prior blocks have different row axes")
        std = v[rows].std(0, unbiased=False)
        floor = (
            max(1e-6, 0.01 * float(std.square().mean().sqrt()))
            if std.max() > 0
            else 1.0
        )
        v = (v - v[rows].mean(0)) / std.clamp_min(floor)
        tensors.append(v)
        widths[name] = v.shape[1]
    x = torch.cat(tensors, 1)
    mu = x[rows].mean(0)
    x = x - mu
    support = x[rows]
    penalty = torch.cat(
        [
            torch.full(
                (widths[n],),
                base_ridge * penalties[n],
                device=target.device,
                dtype=torch.float64,
            )
            for n in blocks
        ]
    )
    k = (support / penalty) @ support.T
    k = (k + k.T) * 0.5
    k.diagonal().add_(1.0)
    y = target.double()
    ym = y.mean(0)
    dual = torch.cholesky_solve(y - ym, torch.linalg.cholesky(k))
    beta = (support.T @ dual) / penalty[:, None]
    pred = x @ beta + ym
    pm = pred[rows].mean(0)
    sd = pred[rows].std(0, unbiased=False).clamp_min(1e-6)
    full = ((pred - pm) / sd).float()
    parts = {}
    at = 0
    for name, width in widths.items():
        val = x[:, at : at + width] @ beta[at : at + width]
        at += width
        parts[name] = ((val - val[rows].mean(0)) / sd).float()
    torch.testing.assert_close(sum(parts.values()), full, rtol=1e-4, atol=5e-5)
    return (
        full,
        parts,
        dict(
            widths=widths,
            penalties=penalties,
            base_ridge=base_ridge,
            fit_only=True,
            standardization="FIT columns; 1% block RMS floor",
            precision="float64",
            operator_sha256=tensor_sha256(beta),
        ),
    )
