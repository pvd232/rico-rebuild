"""Check released-loss cohort invariants and exact KL control comparisons."""

import copy

import numpy as np
import pytest
import torch

from rico.research.response_objective.paper_split_losses import (
    paired_summary,
    require_same_checkpoint,
    validate_axes,
)


def valid_data():
    """Create a disjoint synthetic cohort without response-bearing test fields."""
    return {
        "ids_fit": [f"F{i}" for i in range(733)],
        "ids_tune": [f"V{i}" for i in range(82)],
        "ids_hold": [f"T{i}" for i in range(272)],
        "values": np.zeros((733, 5000), dtype=np.float32),
    }


def test_released_cohort_rejects_overlap_or_hold_truth():
    """Allow only exact released shape and no label-bearing test field."""
    d = valid_data()
    validate_axes(d)
    d["ids_hold"][0] = d["ids_fit"][0]
    with pytest.raises(ValueError):
        validate_axes(d)
    d = valid_data()
    d["truth_hold"] = None
    with pytest.raises(ValueError):
        validate_axes(d)
    d = valid_data()
    d["ids_fit"].append("EXTRA")
    with pytest.raises(ValueError):
        validate_axes(d)


def test_checkpoint_detects_single_parameter_or_policy_change():
    """Reference parity is exact, rather than approximate score agreement."""
    old = {"state_dict": {"w": torch.ones(2)}, "policy": {"epoch": 40}}
    new = copy.deepcopy(old)
    require_same_checkpoint(old, new)
    new["state_dict"]["w"][0] += 1e-5
    with pytest.raises(ValueError):
        require_same_checkpoint(old, new)
    new = copy.deepcopy(old)
    new["policy"]["epoch"] = 50
    with pytest.raises(ValueError):
        require_same_checkpoint(old, new)


def test_paired_score_noop():
    """Identical predictions must have exactly zero paired contrast and interval."""
    result = paired_summary(np.zeros(272))
    assert result["mean_delta_PD"] == 0.0
    assert result["conditional_bootstrap_95"] == [0.0, 0.0]


def test_expanded_cohort_requires_explicit_count():
    """Expanded inputs cannot silently pass the released-only contract."""
    d = valid_data()
    d["ids_fit"] += [f"E{i}" for i in range(970)]
    d["values"] = np.zeros((1703, 5000), dtype=np.float32)
    with pytest.raises(ValueError):
        validate_axes(d)
    validate_axes(d, 1703)
    d["ids_tune"][0] = d["ids_fit"][-1]
    with pytest.raises(ValueError):
        validate_axes(d, 1703)
