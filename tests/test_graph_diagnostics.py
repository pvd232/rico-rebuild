"""Check paired cohort identity and no cross-fit outcome leakage."""

import numpy as np
import pytest

from rico.domain.mil.graph_diagnostics import (
    GraphDiagnostics,
    crossfit_omission,
    pearson,
    unit_rows,
)


def test_matched_cohorts_and_omission_orientation():
    names = np.array(["TREX2", "TANGO6", "other"])
    zero = np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
    on = np.array([[0.4, 0.6, 0.4], [0.3, 0.7, 0.6]])
    d = GraphDiagnostics(names, on, zero)
    assert d.cohorts["harmed"].tolist() == [True, False, False]
    assert d.cohorts["helped"].tolist() == [False, True, False]
    assert d.cohorts["mixed"].tolist() == [False, False, True]
    assert d.effects_by_cohort(-d.effect)["harmed"]["mean"] == pytest.approx(0.15)
    with pytest.raises(ValueError, match="axes"):
        GraphDiagnostics(names, on, zero[:, :2])


def test_crossfit_excludes_all_seed_outcomes_of_query():
    x = np.arange(8, dtype=float).reshape(-1, 1)
    delta = np.stack((np.linspace(-0.1, 0.1, 8), np.linspace(-0.1, 0.1, 8)))
    q = 3
    original = crossfit_omission(x, delta)["prediction"][q]
    delta[:, q] = 100
    changed = crossfit_omission(x, delta)["prediction"][q]
    assert original == changed


def test_pearson_matches_centered_unit_rows():
    x = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    y = np.array([[2.0, 4.0, 6.0], [2.0, 4.0, 6.0]])
    np.testing.assert_allclose(pearson(x, y), [1, -1])
    np.testing.assert_allclose(np.linalg.norm(unit_rows(x), axis=1), 1)
    with pytest.raises(ValueError, match="constant"):
        unit_rows(np.ones((2, 3)))
