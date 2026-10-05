"""Strictly merge declared component outputs into the authenticated dependency state."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch

from rico.domain.mil.tensors import DependencyState

COMPONENT_FIELDS = {
    "response_components": frozenset(
        (
            "memory",
            "memory_mean",
            "memory_std",
            "family_target",
            "response_target",
            "anchor_target",
            "anchors",
            "graph_values",
        )
    ),
    "control_components": frozenset(("control", "shift", "control_family")),
}


def apply_components(
    state: DependencyState, inputs: Mapping[str, Path]
) -> DependencyState:
    for name, expected in COMPONENT_FIELDS.items():
        if name not in inputs:
            continue
        component = torch.load(inputs[name], map_location="cuda", weights_only=True)
        if set(component) != expected:
            raise ValueError("Unexpected component schema: " + name)
        state.update(component)
    return state
