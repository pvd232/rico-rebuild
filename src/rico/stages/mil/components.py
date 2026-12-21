"""Strictly merge declared component outputs into the authenticated dependency state."""

from __future__ import annotations

from typing import Any, cast

from viper.stages import StageContext

from rico.domain.mil.serialization import load_tensor_file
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
    state: DependencyState, context: StageContext[Any]
) -> DependencyState:
    """Replace only the prepared fields belonging to each declared component."""
    for name, expected in COMPONENT_FIELDS.items():
        if name not in context.inputs:
            continue
        component = load_tensor_file(context.input_file(name), device="cuda")
        if set(component) != expected:
            raise ValueError("Unexpected component schema: " + name)
        # The exact field check above rules out overwriting unrelated state.
        # Rebuild the mapping without mutating the authenticated input.
        state = cast(DependencyState, {**state, **component})
    return state
