"""Score frozen P8 predictions on CUDA and export only aggregate scalars."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

REFERENCES = {
    "tune": (82, "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d"),
    "hold": (272, "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8"),
}


@torch.no_grad()
def residual_bank(responses: Tensor, basis: Tensor) -> Tensor:
    """Remove the decoder span against a reorthogonalized CUDA basis."""
    if (
        responses.device.type != "cuda"
        or responses.device != basis.device
        or responses.ndim != 2
        or basis.ndim != 2
        or responses.shape[-1] != basis.shape[0]
    ):
        raise ValueError("FIT responses and decoder basis must share the CUDA gene axis")
    columns = basis.double()
    norms = columns.norm(dim=0, keepdim=True)
    torch.ops.aten._assert_async.msg(
        (norms.isfinite() & (norms > 0)).all(), "Degenerate decoder basis",
    )
    columns = columns / norms
    axes = torch.empty_like(columns)
    rank_floor = torch.finfo(columns.dtype).eps * max(columns.shape)
    for index, vector in enumerate(columns.unbind(1)):
        if index:
            preceding = axes[:, :index]
            vector = vector - preceding @ (preceding.T @ vector)
            vector = vector - preceding @ (preceding.T @ vector)
        norm = vector.norm()
        torch.ops.aten._assert_async.msg(
            norm.isfinite() & (norm > rank_floor), "Rank-deficient decoder basis",
        )
        axes[:, index] = vector / norm
    y = responses.double()
    residual = y - (y @ axes) @ axes.T
    valid = ((residual @ axes).abs() <= 1e-8).all()
    torch.ops.aten._assert_async.msg(valid, "Invalid off-basis residual bank")
    return residual.to(basis.dtype)


def reliability_weights(weights: Tensor, reliability: Tensor) -> Tensor:
    """Rescale FIT donor weights for the off-basis residual, preserving exclusions."""
    if (
        weights.device.type != "cuda"
        or weights.device != reliability.device
        or reliability.ndim != 1
        or weights.shape[-1] != reliability.numel()
    ):
        raise ValueError("Donor weights and reliability must share the CUDA FIT axis")
    adjusted = weights * reliability
    total = adjusted.sum(dim=-1, keepdim=True)
    valid = (adjusted.isfinite() & (adjusted >= 0)).all() & (total.isfinite() & (total > 0)).all()
    torch.ops.aten._assert_async.msg(valid, "Invalid adjusted donor mass")
    return adjusted / total


def pearson_rows(predictions: Tensor, truth: Tensor) -> Tensor:
    """Compute the P8 float64 centered Pearson score for every aligned row."""
    if (
        predictions.device.type != "cuda"
        or predictions.device != truth.device
        or predictions.shape[-2:] != truth.shape
        or predictions.ndim != 3
    ):
        raise ValueError("Expected CUDA arrays aligned on arm, perturbation, and gene")
    x = predictions.double()
    y = truth.double()
    x = x - x.mean(dim=-1, keepdim=True)
    y = y - y.mean(dim=-1, keepdim=True)
    denominator = x.norm(dim=-1) * y.norm(dim=-1)
    torch.ops.aten._assert_async.msg(
        (denominator.isfinite() & (denominator > 0)).all(), "Undefined Pearson score",
    )
    return (x * y).sum(dim=-1) / denominator


def score_frozen(
    split: str,
    reference: Path,
    predictions: Tensor,
    perturbations: tuple[str, ...],
    genes: tuple[str, ...],
) -> Tensor:
    """Open a pinned truth archive after inference and score every arm together."""
    count, expected_digest = REFERENCES[split]
    if len(perturbations) != predictions.shape[-2] or len(genes) != predictions.shape[-1]:
        raise ValueError("Prediction labels differ from the prediction tensor")
    if len(genes) != 5000 or len(set(genes)) != len(genes):
        raise ValueError("Expected the pinned 5,000-gene prediction axis")
    rows = {name: index for index, name in enumerate(perturbations)}
    if len(rows) != len(perturbations):
        raise ValueError("Duplicate prediction perturbations")
    with reference.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_digest:
            raise ValueError(f"{split} reference digest differs")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            names = archive["perts"].astype(str).tolist()
            if len(names) != count or len(set(names)) != count or set(names) != rows.keys():
                raise ValueError(f"{split} reference perturbation axis differs")
            if "genes" in archive.files and archive["genes"].astype(str).tolist() != list(genes):
                raise ValueError(f"{split} reference gene axis differs")
            truth = torch.as_tensor(archive["historical"], device=predictions.device)
    order = torch.tensor([rows[name] for name in names], device=predictions.device)
    return pearson_rows(predictions.index_select(-2, order), truth).mean(dim=-1)


def export_scalars(scores: dict[str, Tensor]) -> dict[str, float]:
    """Materialize each named zero-dimensional CUDA metric at the result boundary."""
    for score in scores.values():
        if score.ndim or score.device.type != "cuda":
            raise ValueError("Only final CUDA scalar metrics can be exported")
        torch.ops.aten._assert_async.msg(score.isfinite(), "Nonfinite exported score")
    return {name: float(score.item()) for name, score in scores.items()}
