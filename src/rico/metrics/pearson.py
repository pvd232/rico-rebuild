"""Evaluation metrics for cellular perturbation readouts."""

from __future__ import annotations

import math

import numpy as np
import torch

NUMPY_PEARSON_DELTA_EVALUATOR = "src/rico/metrics/pearson.py::pearson_delta"
TORCH_PEARSON_DELTA_EVALUATOR = "src/rico/metrics/pearson.py::pearson_delta_torch"
AUTO_PEARSON_DELTA_EVALUATOR = "auto"


def pearson_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute row-wise Pearson correlation between two 2D matrices."""
    A = np.asarray(a, dtype=np.float64, order="C")
    B = np.asarray(b, dtype=np.float64, order="C")
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError(
            f"expected identical 2D shape, got A={list(A.shape)} B={list(B.shape)}"
        )

    A0 = A - A.mean(axis=1, keepdims=True)
    B0 = B - B.mean(axis=1, keepdims=True)
    den = np.linalg.norm(A0, axis=1) * np.linalg.norm(B0, axis=1) + 1e-8
    return (np.sum(A0 * B0, axis=1) / den).astype(np.float64, copy=False)


def pearson_delta(pred_deltas: np.ndarray, true_deltas: np.ndarray) -> float:
    """Calculate mean holdout Pearson Delta across all valid condition rows."""
    rows = pearson_rows(pred_deltas, true_deltas)
    rows = np.asarray(rows, dtype=np.float64)
    rows = rows[np.isfinite(rows)]
    return float(np.mean(rows)) if int(rows.size) else float("nan")


def _pearson_rows_torch(
    pred_deltas: np.ndarray | torch.Tensor,
    true_deltas: np.ndarray | torch.Tensor,
    *,
    device: str,
) -> torch.Tensor:
    """Correlate each perturbation's predicted and measured changes across genes."""
    execution_device = torch.device(device)
    A = torch.as_tensor(pred_deltas, dtype=torch.float64, device=execution_device)
    B = torch.as_tensor(true_deltas, dtype=torch.float64, device=execution_device)
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError(
            f"expected identical 2D shape, got A={list(A.shape)} B={list(B.shape)}"
        )

    A0 = A - A.mean(dim=1, keepdim=True)
    B0 = B - B.mean(dim=1, keepdim=True)
    den = torch.linalg.vector_norm(A0, dim=1) * torch.linalg.vector_norm(B0, dim=1)
    return torch.sum(A0 * B0, dim=1) / torch.clamp(den, min=1.0e-8)


@torch.no_grad()
def selection_pearson(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """Rank checkpoints on the same set of TUNE perturbations at every epoch.

    Compute each correlation and the mean in float64 on the prediction device.
    A constant profile contributes zero. An invalid row invalidates the score,
    since dropping it would let checkpoints compete on different perturbations.
    Only the scalar mean moves back to the host.
    """
    rows = _pearson_rows_torch(predictions, targets, device=str(predictions.device))
    if min(predictions.shape) == 0:
        raise ValueError("TUNE requires nonempty perturbation and gene axes")
    score = float(rows.mean())
    if not math.isfinite(score):
        raise ValueError("Nonfinite TUNE prediction, target or correlation")
    return score


def pearson_delta_torch(
    pred_deltas: np.ndarray | torch.Tensor,
    true_deltas: np.ndarray | torch.Tensor,
    *,
    device: str = "cpu",
) -> float:
    """Average finite row correlations when rescoring saved expression profiles."""
    rows = _pearson_rows_torch(pred_deltas, true_deltas, device=device)
    rows = rows[torch.isfinite(rows)]
    return float(rows.mean().detach().cpu()) if rows.numel() else float("nan")


def resolve_pearson_delta_evaluator(
    evaluator: str,
) -> tuple[str, str]:
    """Select the concrete PearsonDelta function and execution device."""
    if evaluator == AUTO_PEARSON_DELTA_EVALUATOR:
        if torch.cuda.is_available():
            return TORCH_PEARSON_DELTA_EVALUATOR, "cuda"
        return NUMPY_PEARSON_DELTA_EVALUATOR, "cpu"
    if evaluator == TORCH_PEARSON_DELTA_EVALUATOR:
        return evaluator, "cuda" if torch.cuda.is_available() else "cpu"
    if evaluator == NUMPY_PEARSON_DELTA_EVALUATOR:
        return NUMPY_PEARSON_DELTA_EVALUATOR, "cpu"
    raise ValueError(f"unsupported PearsonDelta evaluator: {evaluator}")


def score_pearson_delta(
    pred_deltas: np.ndarray,
    true_deltas: np.ndarray,
    *,
    evaluator: str = AUTO_PEARSON_DELTA_EVALUATOR,
) -> tuple[float, str, str]:
    """Score PearsonDelta and return score, concrete evaluator, and device."""
    selected, device = resolve_pearson_delta_evaluator(evaluator)
    if selected == TORCH_PEARSON_DELTA_EVALUATOR:
        return (
            pearson_delta_torch(pred_deltas, true_deltas, device=device),
            selected,
            device,
        )
    return pearson_delta(pred_deltas, true_deltas), selected, device
