"""Observe FIT-only track normalization and invalid raw-profile rejection."""

import numpy as np
import pytest

from rico.priors.regulatory_profiles import standardize_profiles


def test_query_profiles_cannot_change_fitted_track_statistics():
    """Changing query-region evidence leaves FIT means, scales and features identical."""
    raw = np.arange(1, 25, dtype=np.float32).reshape(4, 3, 2)
    fit = np.asarray([0, 2], dtype=np.int64)
    expected, mean, scale = standardize_profiles(raw, fit)
    changed = raw.copy()
    changed[[1, 3]] *= 100
    actual, actual_mean, actual_scale = standardize_profiles(changed, fit)
    np.testing.assert_array_equal(mean, actual_mean)
    np.testing.assert_array_equal(scale, actual_scale)
    np.testing.assert_array_equal(expected[fit], actual[fit])
    assert not np.array_equal(expected[[1, 3]], actual[[1, 3]])


@pytest.mark.parametrize("invalid", [-1.0, np.nan, np.inf])
def test_invalid_raw_profiles_are_rejected(invalid: float):
    """Negative or nonfinite source values fail before log transformation."""
    raw = np.ones((2, 3, 2), dtype=np.float32)
    raw[1, 0, 0] = invalid
    with pytest.raises(ValueError, match="finite and nonnegative"):
        standardize_profiles(raw, np.asarray([0], dtype=np.int64))
