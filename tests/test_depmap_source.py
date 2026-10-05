"""Observe pairwise-complete Pearson behavior with independently missing gene values."""

import numpy as np
import pytest

from rico.priors.depmap import pairwise_complete_pearson


def test_pairwise_complete_pearson_matches_shared_observations():
    """Missing values select observations per pair; constant profiles emit zero."""
    raw = np.array(
        [
            [1.0, 8.0, 2.0, 5.0],
            [2.0, np.nan, 3.0, 5.0],
            [np.nan, 6.0, 5.0, 5.0],
            [4.0, 4.0, np.nan, 5.0],
            [5.0, 2.0, 6.0, 5.0],
            [6.0, 1.0, 8.0, 5.0],
        ]
    )
    correlation, counts = pairwise_complete_pearson(raw)
    for i in range(4):
        for j in range(4):
            keep = np.isfinite(raw[:, i]) & np.isfinite(raw[:, j])
            assert counts[i, j] == keep.sum()
            if i == 3 or j == 3:
                assert correlation[i, j] == 0
            else:
                expected = np.corrcoef(raw[keep, i], raw[keep, j])[0, 1]
                assert correlation[i, j] == pytest.approx(expected, abs=1e-12)
