"""Protect the one-factor comparisons in the representation sweep."""

import pytest
import torch

from rico.domain.hopfield.asymmetric.retrieval import views
from rico.domain.hopfield.asymmetric.training import select_policy


def test_extra_coordinates_preserve_original_layout() -> None:
    base = torch.arange(128).reshape(2, 64).float()
    extra = base + 3
    wide = views(torch.cat((base, extra), dim=1))
    assert torch.equal(wide[:, 64:], views(base)[:, 64:])
    assert torch.equal(wide[:, :64], extra)
    zeros = torch.zeros_like(base)
    assert torch.equal(views(zeros, base), torch.cat((zeros, base, zeros), dim=1))
    with pytest.raises(ValueError):
        views(torch.cat((base, extra), dim=1), base)


def test_restricted_grid_saves_every_candidate() -> None:
    scores = []
    sim = torch.linspace(0, 1, 120)[None]
    values = torch.arange(360).reshape(120, 3).float()
    shift = torch.zeros(1, 3)
    best, _ = select_policy(
        sim, values, shift, values[:1], 10, counts=(10, 25, 50, 100), scores=scores
    )
    assert len(scores) == 20
    assert {row["topk"] for row in scores} == {10, 25, 50, 100}
    assert best == max(scores, key=lambda row: row["tune_PD"])
