"""FIT-wide ridge reconstruction auxiliary objective."""

from __future__ import annotations

import torch

from rico.domain.mil.settings import PredictorLoss


def fixed_target_varpro(
    query: torch.Tensor,
    target: torch.Tensor,
    *,
    ridge: float = PredictorLoss().reconstruction_ridge,
) -> torch.Tensor:
    """Fit a ridge regression on FIT queries and penalize each output gene equally."""
    q, t = query.double(), target.double()
    qm, tm = q.mean(0), t.mean(0)
    x, y = q - qm, t - tm
    normal = x.T @ x / len(x) + ridge * torch.eye(
        q.shape[1], device=q.device, dtype=q.dtype
    )
    with torch.no_grad():
        w = torch.linalg.solve(normal, x.T @ y / len(x))
        b = tm - qm @ w
    return (
        torch.nn.functional.mse_loss(q @ w + b, t)
        + ridge * w.square().sum() / t.shape[1]
    )
