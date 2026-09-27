"""Verify fixed-validation readout calibration and exact identity behavior."""

import numpy as np
import pytest
import torch

from rico.research.response_objective.readout_calibration import (
    SCALES,
    add_shift,
    parent_path,
    select_scale,
)


def test_default_is_exact_and_inputs_unchanged():
    """Scale one is the original addition, and calibration cannot mutate inputs."""
    torch.manual_seed(73)
    x, s = torch.randn(5, 9), torch.randn(5, 9)
    xx, ss = x.clone(), s.clone()
    assert torch.equal(add_shift(x, s, 1), x + s)
    assert torch.equal(add_shift(x, s, 0), x)
    assert torch.equal(add_shift(x, s, 0.5), x + 0.5 * s)
    assert torch.equal(x, xx) and torch.equal(s, ss)


def test_mean_selection_not_best_seed_and_tie_favors_default():
    """Select a common scalar across all seeds, with explicit default tie handling."""
    scores = np.full((len(SCALES), 3), 0.5)
    assert select_scale(scores) == 0
    scores[1] = [1, 0.1, 0.1]
    scores[2] = [0.6, 0.6, 0.6]
    assert select_scale(scores) == 2


def test_invalid_inputs_fail_before_scoring():
    """Reject malformed axes, nonfinite scalars/scores and unsafe parent IDs."""
    x = torch.ones(2, 3)
    for scale in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            add_shift(x, x, scale)
    with pytest.raises(ValueError):
        add_shift(x, torch.ones(3, 3), 1)
    with pytest.raises(ValueError):
        select_scale(np.ones((8, 1)))
    with pytest.raises(ValueError):
        select_scale(np.full((8, 3), np.nan))
    with pytest.raises(ValueError):
        parent_path("../other")
