"""FIT cell-bag teacher losses against fixed response targets."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch.nn import functional as F

from rico.metrics.correlation import mil_row_correlation


def teacher_terms(
    key: torch.Tensor,
    z: torch.Tensor,
    fit: Mapping[str, torch.Tensor],
    bank: torch.Tensor,
    idx: torch.Tensor,
    coordinates: torch.Tensor,
    epoch: int,
) -> dict[str, torch.Tensor]:
    mem, mean, std = fit["memory"], fit["mean"], fit["std"]
    logits = (key @ bank.T / 0.1).scatter(1, idx[:, None], -torch.inf)
    pred = logits.softmax(1) @ mem
    fade = 1.0 if epoch <= 5 else 1.0 - 0.9 * (min(epoch, 15) - 5) / 10
    parts = dict(
        direct_coefficient=(z - (mem[idx] - mean) / std).square().mean(),
        direct_gene=((z * std + mean) @ fit["decoder"].T - fit["matched"][idx])
        .square()
        .mean(),
        retrieval_coefficient=((pred - mem[idx]) / std).square().mean(),
        retrieval_correlation=0.2
        * (
            1
            - mil_row_correlation(
                pred @ fit["decoder"].T + fit["shift"][idx], fit["global_truth"][idx]
            )
        ).mean(),
        anchor=fade * (1 - F.cosine_similarity(key, coordinates[idx], dim=1)).mean(),
        direct_gene_correlation=0.2
        * (
            1
            - mil_row_correlation(
                (z * std + mean) @ fit["decoder"].T + fit["shift"][idx],
                fit["global_truth"][idx],
            )
        ).mean(),
    )
    return parts
