"""The label-informed oracle never loses a full-model option and breaks ties conservatively."""

import numpy as np

from rico.experiments.p7_tune_oracle import choose


def test_oracle_preserves_full_and_prefers_full_on_ties() -> None:
    full = np.array([0.2, 0.4, 0.7])
    zero = np.tile(full[:, None], (1, 6))
    zero[1, 2] = 0.45
    off = np.array([0.2, 0.46, 0.6])
    one, both, one_choice, both_choice = choose(full, zero, off)
    np.testing.assert_array_equal(one, [0.2, 0.45, 0.7])
    np.testing.assert_array_equal(both, [0.2, 0.46, 0.7])
    np.testing.assert_array_equal(one_choice, [0, 3, 0])
    np.testing.assert_array_equal(both_choice, [0, 7, 0])
