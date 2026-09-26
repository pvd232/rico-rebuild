"""Verify common-test matching is exact and independent of response values."""

import pytest

from rico.research.response_objective.paper_split_report import shared_rows


def test_common_rows_preserve_each_original_axis() -> None:
    """Return the same gene despite unequal ordering and nonshared test members."""
    assert shared_rows(["B", "A"], ["A", "C"]) == (["A"], [1], [0])


def test_ambiguous_or_empty_intersections_fail() -> None:
    """Duplicate identities cannot silently collapse into an evaluation row."""
    with pytest.raises(ValueError):
        shared_rows(["A", "A"], ["A"])
    with pytest.raises(ValueError):
        shared_rows(["A"], ["B"])
