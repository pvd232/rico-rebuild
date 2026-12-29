"""Optimizer parameter groups and model constraints."""

from __future__ import annotations

from typing import Any

import torch

from rico.domain.mil.spectral_constraints import evidence_maps, project_spectral_ball_

from .retrieval import PriorWeightedDonorRetrieval
from .settings import PredictorUpdates


def optimizers(
    model: PriorWeightedDonorRetrieval,
    settings: PredictorUpdates = PredictorUpdates(),
) -> tuple[torch.optim.AdamW, torch.optim.Adam]:
    context = [
        p
        for n, p in model.named_parameters()
        if n.endswith((".context_weight", ".context_shift"))
    ]
    context_ids = {id(p) for p in context}
    backbone = list(model.core.student.parameters()) + model.core.graph_parameters()
    groups: list[dict[str, Any]] = [
        dict(
            params=[
                p for p in backbone if p.requires_grad and id(p) not in context_ids
            ],
            weight_decay=settings.weight_decay,
            lr=settings.learning_rate,
            role="backbone",
        ),
        dict(
            params=[model.matrix],
            weight_decay=0.0,
            lr=settings.learning_rate * settings.matrix_multiplier,
            role="backbone",
        ),
        dict(
            params=[model.log_temperature],
            weight_decay=0.0,
            lr=settings.learning_rate * settings.temperature_multiplier,
            role="backbone",
        ),
        dict(
            params=list(model.activity.parameters())
            + [
                p
                for n, p in model.shared_decoder.named_parameters()
                if n not in ("activity_gain", "basis")
            ],
            weight_decay=0.0,
            lr=settings.learning_rate,
            role="mechanism",
        ),
        dict(
            params=context, weight_decay=0.0, lr=settings.learning_rate, role="context"
        ),
    ]
    groups.append(
        dict(
            params=[model.log_family_interaction_ratio],
            weight_decay=0.0,
            lr=settings.learning_rate * settings.interaction_multiplier,
            role="backbone",
        )
    )
    if model.learned_identity is not None:
        groups.append(
            dict(
                params=list(model.learned_identity.parameters()),
                weight_decay=0.0,
                lr=settings.learning_rate,
                role="backbone",
            )
        )
    if model.coefficient_head is not None:
        groups = [
            group for group in groups if all(p.requires_grad for p in group["params"])
        ]
        groups.append(
            dict(
                params=list(model.coefficient_head.parameters()),
                weight_decay=settings.weight_decay,
                lr=settings.learning_rate,
                role="backbone",
            )
        )
    optimizer = torch.optim.AdamW(groups, fused=True)
    gain_optimizer = torch.optim.Adam(
        [model.shared_decoder.activity_gain], lr=settings.gain_rate
    )
    actual = [
        id(p)
        for opt in (optimizer, gain_optimizer)
        for group in opt.param_groups
        for p in group["params"]
    ]
    if len(actual) != len(set(actual)) or set(actual) != {
        id(p) for p in model.parameters() if p.requires_grad
    }:
        raise ValueError("Optimizer coverage differs from trainable model parameters")
    return optimizer, gain_optimizer


def schedule_rates(optimizer: torch.optim.Optimizer, factor: float) -> None:
    """Apply the pass schedule to the initial rate, including after restoring Adam state."""
    for group in optimizer.param_groups:
        initial = group.setdefault("initial_lr", group["lr"])
        group["lr"] = initial * factor


def constrain(model: PriorWeightedDonorRetrieval) -> None:
    model.core.constrain()
    project_spectral_ball_(evidence_maps(model.core), 1.0)
    model.shared_decoder.constrain()
    model.activity.constrain()
    if model.learned_identity is not None:
        torch.ops.aten._assert_async.msg(
            model.learned_identity.projection[
                model.learned_identity.inactive
            ].count_nonzero()
            == 0,
            "Excluded annotation moved",
        )
