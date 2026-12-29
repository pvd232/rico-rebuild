"""FIT cell-bag teacher losses against fixed response targets."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch.nn import functional as F

from rico.domain.mil.settings import TeacherUpdates
from rico.metrics.correlation import mil_row_correlation


def teacher_terms(
    key: torch.Tensor,
    z: torch.Tensor,
    fit: Mapping[str, torch.Tensor],
    bank: torch.Tensor,
    idx: torch.Tensor,
    coordinates: torch.Tensor,
    epoch: int,
    settings: TeacherUpdates = TeacherUpdates(),
) -> dict[str, torch.Tensor]:
    mem, mean, std = fit["memory"], fit["mean"], fit["std"]
    elapsed = max(0, min(epoch, settings.fade_end) - settings.fade_start)
    fade = 1.0 - (1.0 - settings.final_anchor_weight) * elapsed / (
        settings.fade_end - settings.fade_start
    )
    # Preserve the reference summation order. Omitted branches have no gradient.
    parts: dict[str, torch.Tensor] = {}
    if settings.objective != "no_direct":
        parts["direct_coefficient"] = (z - (mem[idx] - mean) / std).square().mean()
        parts["direct_gene"] = (
            ((z * std + mean) @ fit["decoder"].T - fit["matched"][idx]).square().mean()
        )
    if settings.objective != "no_retrieval":
        logits = (key @ bank.T / settings.retrieval_temperature).scatter(
            1, idx[:, None], -torch.inf
        )
        pred = logits.softmax(1) @ mem
        parts["retrieval_coefficient"] = ((pred - mem[idx]) / std).square().mean()
        parts["retrieval_correlation"] = (
            settings.retrieval_correlation
            * (
                1
                - mil_row_correlation(
                    pred @ fit["decoder"].T + fit["shift"][idx],
                    fit["global_truth"][idx],
                )
            ).mean()
        )
    parts["anchor"] = (
        fade * (1 - F.cosine_similarity(key, coordinates[idx], dim=1)).mean()
    )
    if settings.objective != "no_direct":
        parts["direct_gene_correlation"] = (
            settings.direct_correlation
            * (
                1
                - mil_row_correlation(
                    (z * std + mean) @ fit["decoder"].T + fit["shift"][idx],
                    fit["global_truth"][idx],
                )
            ).mean()
        )
    return parts
