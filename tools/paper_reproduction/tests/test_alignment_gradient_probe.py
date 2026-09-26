"""Focused fixtures for the FIT-only AdaPert alignment-gradient diagnostic."""

from __future__ import annotations

import torch

from tools.paper_reproduction.sprints.alignment_gradient_probe import (
    choose_rows,
    geometry,
    parameter_group,
)


def test_choose_rows_is_deterministic_and_excludes_control() -> None:
    """Sampling depends only on row/node labels and never selects control rows."""
    nodes = torch.tensor([9, 1, 2, 9, 3, 4, 5, 9, 6, 7, 8, 0])
    first = choose_rows(nodes, ctrl_id=9, count=5)
    second = choose_rows(nodes, ctrl_id=9, count=5)
    assert torch.equal(first, second)
    assert bool((nodes[first] != 9).all())
    assert len(torch.unique(first)) == 5


def test_geometry_distinguishes_collapse_from_spread() -> None:
    """Stable rank is zero for identical rows and larger for orthogonal spread."""
    collapsed = torch.ones(4, 3)
    spread = torch.eye(4)
    assert geometry(collapsed)["centered_stable_rank"] == 0.0
    assert geometry(spread)["centered_stable_rank"] > 1.0


def test_parameter_groups_cover_alignment_paths() -> None:
    """Mechanisms map to the intended gradient-accounting groups."""
    assert parameter_group("structural.layers.0.weight") == "structural"
    assert parameter_group("semantic_projection.weight") == "selector"
    assert parameter_group("score_query.weight") == "selector"
    assert parameter_group("decoder.0.weight") == "predictor"
    assert parameter_group("basal.0.weight") == "predictor"
    assert parameter_group("response_projection.0.weight") == "response_projection"


def test_cosine_counts_nonoverlapping_parameter_norms() -> None:
    """Absent gradients are zero coordinates, not permission to drop a vector norm."""
    from tools.paper_reproduction.sprints.alignment_gradient_probe import group_cosine

    named = [
        ("decoder.first", torch.nn.Parameter(torch.zeros(1))),
        ("decoder.second", torch.nn.Parameter(torch.zeros(1))),
    ]
    left = {"decoder.first": torch.tensor([1.0]), "decoder.second": torch.tensor([1.0])}
    right = {"decoder.first": torch.tensor([1.0]), "decoder.second": None}
    result = group_cosine(named, left, right)["predictor"]
    assert abs(result - 2**-0.5) < 1e-12
