"""Verify retrospective arithmetic without implying unavailable matched truth."""

import numpy as np

from rico.research.response_objective.ranking_reversal import (
    correlation,
    difference_summary,
    mse_decomposition,
)


def test_common_shift_can_reverse_pearson_order() -> None:
    """A shared additive shift need not preserve two models' Pearson ranking."""
    truth = np.array([[1.0, -1.0, 0.0]])
    first = truth.copy()
    second = np.array([[0.9, -0.8, -0.1]])
    shift = -2 * truth
    assert correlation(first, truth)[0] > correlation(second, truth)[0]
    assert correlation(first + shift, truth)[0] < correlation(second + shift, truth)[0]
    np.testing.assert_array_equal(first, truth)


def test_global_mse_decomposition_includes_interaction() -> None:
    """The cross term is necessary and the rowwise decomposition is exact."""
    rng = np.random.default_rng(917)
    pred, truth, shift, matched = [rng.normal(size=(11, 9)) for _ in range(4)]
    d = mse_decomposition(pred, truth, shift, matched)
    np.testing.assert_allclose(
        d["global_MSE"], d["matched_MSE"] + d["shift_MSE"] + d["cross_term"], atol=1e-12
    )
    assert np.any(np.abs(d["cross_term"]) > 1e-3)


def test_contributions_are_to_macro_mean_not_weighted_by_cells() -> None:
    """Per-perturbation contributions sum to the unweighted benchmark score gap."""
    d = np.arange(10, dtype=float) / 100 - 0.04
    result = difference_summary(d, [str(i) for i in range(10)])
    assert (
        abs(sum(r["mean_contribution"] for r in result["worst10"]) - d.mean()) < 1e-12
    )
