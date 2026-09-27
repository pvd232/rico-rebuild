"""Check original-split transfer contracts and inference-time donor identity removal."""

import copy

import pytest
import torch

from rico.research.response_objective.original_split_final import (
    CANDIDATES,
    original_inputs,
)
from rico.research.response_objective.prediction_loss import KEY_SOURCE
from rico.research.response_objective.validation_search import bind


def fixture_data() -> dict:
    """Construct disjoint original-sized data without response truth for HOLD."""
    f = torch.ones(1427, 64)
    return {
        "ids_fit": ["fit_" + str(i) for i in range(1427)],
        "ids_tune": ["tune_" + str(i) for i in range(357)],
        "ids_hold": ["hold_" + str(i) for i in range(273)],
        "values": torch.zeros(1427, 5000),
        "family_fit": f,
        "keys": {KEY_SOURCE: f.clone(), "matched_control_svd64": f.clone()},
        "query_family_by_arm": {"kl_only": f.clone()},
    }


def test_original_contract_preserves_tensors_and_removes_unused_control_key():
    """Only redundant aliases and inactive keys may be removed."""
    data = fixture_data()
    out = original_inputs(data)
    assert out["values"] is data["values"] and out["family_fit"] is data["family_fit"]
    assert list(out["keys"]) == [KEY_SOURCE]
    assert "query_family_by_arm" not in out and "query_family_by_arm" in data


def test_wrong_membership_or_heldout_response_rejected():
    """Refuse contamination, wrong protocol or unseen truth in optimizer data."""
    for mutation in ("overlap", "count", "truth", "override"):
        data = fixture_data()
        if mutation == "overlap":
            data["ids_hold"][0] = data["ids_fit"][0]
        elif mutation == "count":
            data["ids_tune"].pop()
        elif mutation == "truth":
            data["truth_hold"] = torch.zeros(273, 5000)
        else:
            data["query_family_by_arm"]["kl_only"] *= 2
        with pytest.raises(ValueError):
            original_inputs(data)


def test_registered_pairs_only_change_the_declared_mechanism():
    """Each lower-MSE arm has the identical KL-only architecture and input policy."""
    assert len(CANDIDATES) == 6
    for i in (0, 2, 4):
        a = CANDIDATES[i].model_dump()
        b = CANDIDATES[i + 1].model_dump()
        for k in a:
            if k not in ("name", "mse_ratio"):
                assert a[k] == b[k]
        assert a["mse_ratio"] == 0 and b["mse_ratio"] == 0.1
    for c in CANDIDATES[2:]:
        assert c.donor_family_scale == 0
        assert c.settings.epochs == 180


def test_donor_removal_does_not_remove_query_family_or_values():
    """The response-only intervention masks donor identity, not inference input."""
    data = original_inputs(fixture_data())
    saved = copy.deepcopy(data)
    out = bind(data, CANDIDATES[2])
    assert torch.count_nonzero(out["donor_family_fit"]) == 0
    assert torch.equal(out["family_fit"], saved["family_fit"])
    assert out["values"] is data["values"]
    assert torch.equal(out["keys"][KEY_SOURCE], saved["keys"][KEY_SOURCE])
