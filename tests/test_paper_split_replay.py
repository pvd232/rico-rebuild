"""Validate released control handling and new benchmark isolation rules."""

import pytest

from rico.research.architecture_sweep.io import read, sha
from rico.research.response_objective.paper_split_inputs import (
    MANIFEST,
    MANIFEST_SHA,
    released_partition,
)


def test_released_membership_and_controls() -> None:
    """Count 733 treated training genes, not 734 including the control token."""
    assert sha(MANIFEST) == MANIFEST_SHA
    partition = released_partition(read(MANIFEST))
    assert tuple(len(getattr(partition, s)) for s in ("fit", "tune", "hold")) == (
        733,
        82,
        272,
    )
    assert "ctrl" not in partition.fit
    assert not set(partition.fit) & (set(partition.tune) | set(partition.hold))
    assert not set(partition.tune) & set(partition.hold)


def test_normalized_duplicate_is_rejected() -> None:
    """Different condition spellings cannot put one gene on two split axes."""
    with pytest.raises(ValueError):
        released_partition(
            {"train": ["A+ctrl", "ctrl"], "val": ["ctrl+A"], "test": ["B+ctrl"]}
        )


def test_control_validation_and_double_targets_are_rejected() -> None:
    """Controls are not scored perturbations and multi-target inputs need another task."""
    with pytest.raises(ValueError):
        released_partition({"train": ["A+ctrl"], "val": ["ctrl"], "test": ["B+ctrl"]})
    with pytest.raises(ValueError):
        released_partition({"train": ["A+B"], "val": ["C+ctrl"], "test": ["D+ctrl"]})
