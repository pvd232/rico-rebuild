"""Score predicted changes in gene expression for each perturbation."""

from __future__ import annotations

import math

import numpy as np
import torch

from rico.metrics.correlation import row_correlation


@torch.no_grad()
def pearson_rows(
    predictions: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    *,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Correlate predicted and measured changes across genes in float64.

    Rows must refer to the same perturbations and columns to the same genes.
    Keep training tensors on their device. Saved NumPy arrays use the CPU.
    """
    x = torch.as_tensor(predictions, dtype=torch.float64, device=device)
    y = torch.as_tensor(targets, dtype=torch.float64, device=x.device)
    return row_correlation(x, y)


def pearson_delta_torch(
    pred_deltas: np.ndarray | torch.Tensor,
    true_deltas: np.ndarray | torch.Tensor,
    *,
    device: str | torch.device | None = None,
) -> float:
    """Give every perturbation equal weight in checkpoint selection and evaluation.

    Reject incomplete scores so every candidate faces the same perturbations.
    During GPU training only the scalar mean moves to the CPU.
    """
    score = float(pearson_rows(pred_deltas, true_deltas, device=device).mean())
    if not math.isfinite(score):
        raise ValueError("Nonfinite prediction, target or correlation")
    return score
