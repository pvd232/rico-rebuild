"""Test exact-complement training expansion and unchanged evaluation surfaces."""

import copy

import pytest
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.research.response_objective.paper_split_inputs import expanded_partition
from rico.research.response_objective.paper_train_extension import same_evaluation


def test_only_omitted_targets_are_appended() -> None:
    """Keep released order, append the exact source complement, and never move VAL/TEST."""
    released = PerturbationSplitOrder(fit=("B", "A"), tune=("V",), hold=("T",))
    expanded, added = expanded_partition(released, ["X", "V", "A", "T", "Z", "B"])
    assert expanded.fit == ("B", "A", "X", "Z")
    assert expanded.tune == released.tune and expanded.hold == released.hold
    assert added == ["X", "Z"]
    again, more = expanded_partition(expanded, ["X", "V", "A", "T", "Z", "B"])
    assert again == expanded and more == []


@pytest.mark.parametrize(
    "universe", [["A", "V"], ["A", "V", "T", "A"], ["A", "V", "T", "ctrl"]]
)
def test_invalid_universe_fails(universe: list[str]) -> None:
    """Reject missing released targets, duplicate genes and a control donor."""
    released = PerturbationSplitOrder(fit=("A",), tune=("V",), hold=("T",))
    with pytest.raises(ValueError):
        expanded_partition(released, universe)


def test_same_eval_accepts_expanded_train_only() -> None:
    """Extra training rows may not change the ordered scoring cohort."""
    old = {
        "ids_fit": ["A"],
        "ids_tune": ["V"],
        "ids_hold": ["T"],
        "gene_ids": ["G1", "G2"],
        "truth_tune": torch.tensor([[1.0, 2.0]]),
    }
    new = copy.deepcopy(old)
    new["ids_fit"] = ["A", "X"]
    same_evaluation(new, old)


@pytest.mark.parametrize(
    "change",
    ["ids_tune", "ids_hold", "gene_ids", "truth_tune", "donor_overlap", "truth_hold"],
)
def test_evaluation_drift_is_rejected(change: str) -> None:
    """Reject changed labels, truth, response access or evaluation donors."""
    old = {
        "ids_fit": ["A"],
        "ids_tune": ["V"],
        "ids_hold": ["T"],
        "gene_ids": ["G1", "G2"],
        "truth_tune": torch.tensor([[1.0, 2.0]]),
    }
    new = copy.deepcopy(old)
    if change == "truth_tune":
        new[change] = torch.tensor([[2.0, 2.0]])
    elif change == "truth_hold":
        new[change] = torch.zeros(1, 2)
    elif change == "donor_overlap":
        new["ids_fit"] = ["A", "T"]
    else:
        new[change] = ["wrong"]
    with pytest.raises(ValueError):
        same_evaluation(new, old)
