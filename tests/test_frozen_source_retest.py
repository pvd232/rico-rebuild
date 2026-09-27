"""Regression tests for frozen-stack donor-source comparisons."""

import numpy as np
import pytest
import torch

from rico.research.response_objective.frozen_source_retest import (
    bind_source,
    project_controls,
    source_candidate,
)
from rico.research.response_objective.prediction_loss import KEY_SOURCE
from rico.research.response_objective.validation_search import Candidate, bind


def fixture():
    """Produce independently varying effects, baselines, and biological identity."""
    rng = np.random.default_rng(734)
    data = {
        "coefficient_fit": torch.from_numpy(
            rng.normal(size=(75, 70)).astype(np.float32)
        ),
        "decoder": torch.from_numpy(rng.normal(size=(100, 70)).astype(np.float32)),
        "values": torch.from_numpy(rng.normal(size=(75, 100)).astype(np.float32)),
        "family_fit": torch.from_numpy(rng.normal(size=(75, 64)).astype(np.float32)),
        "family_tune": torch.from_numpy(rng.normal(size=(8, 64)).astype(np.float32)),
        "coefficient_tune": torch.from_numpy(
            rng.normal(size=(8, 70)).astype(np.float32)
        ),
        "keys": {KEY_SOURCE: torch.zeros(75, 64)},
    }
    controls = rng.normal(size=(75, 70)).astype(np.float32)
    c = Candidate(
        name="training_warmer",
        key_geometry="decoded_white",
        donor_family_scale=0,
        mse_ratio=0.1,
        teacher_multiplier=1.4,
        settings={"training_temperature": 0.065},
    )
    return data, controls, {"candidate": c.model_dump()}


def test_observed_arm_preserves_exact_bind():
    """Frozen observed geometry must use unchanged baseline arithmetic."""
    data, u, preset = fixture()
    c = source_candidate(preset, "observed_effect")
    a = bind(data, c)
    b = bind_source(data, c, u)
    assert torch.equal(a["keys"][KEY_SOURCE], b["keys"][KEY_SOURCE])
    assert torch.count_nonzero(b["donor_family_fit"]) == 0
    assert b["coefficient_fit"] is data["coefficient_fit"]
    assert b["values"] is data["values"]


def test_control_changes_only_donor_information():
    """Control keys must not leak into teacher coefficients or measured values."""
    data, u, preset = fixture()
    original = data["keys"][KEY_SOURCE].clone()
    a = bind_source(data, source_candidate(preset, "observed_effect"), u)
    b = bind_source(data, source_candidate(preset, "matched_control"), u)
    assert not torch.equal(a["keys"][KEY_SOURCE], b["keys"][KEY_SOURCE])
    for k in (
        "coefficient_fit",
        "coefficient_tune",
        "values",
        "decoder",
        "family_fit",
        "family_tune",
    ):
        assert b[k] is data[k]
    assert torch.equal(data["keys"][KEY_SOURCE], original)
    assert torch.count_nonzero(b["donor_family_fit"]) == 0
    transform = b["key_transform_arrays"]
    recovered = 0.25 * (
        0.8
        * (u @ transform["metric_map"] @ transform["projection"] - transform["mean"])
        / transform["scale"]
    )
    np.testing.assert_array_equal(
        recovered.astype(np.float32), b["keys"][KEY_SOURCE].numpy()
    )


def test_identity_only_explicitly_restores_family():
    """Identity-only is not a meaningless all-zero donor bank."""
    data, u, preset = fixture()
    c = source_candidate(preset, "identity_only")
    b = bind_source(data, c, u)
    assert c.donor_family_scale == 1
    assert torch.count_nonzero(b["keys"][KEY_SOURCE]) == 0
    assert "key_transform_arrays" not in b
    assert torch.equal(b.get("donor_family_fit", b["family_fit"]), data["family_fit"])
    assert c.settings.training_temperature == 0.065 and c.teacher_multiplier == 1.4


def test_control_projection_is_baseline_not_effect():
    """Projection is exactly the historical control-mean ridge operation."""
    rng = np.random.default_rng(10)
    m = rng.normal(size=(4, 20)).astype(np.float32)
    b = rng.normal(size=(20, 5)).astype(np.float32)
    centered = b - b.mean(0, keepdims=True)
    expected = (
        m
        @ np.linalg.solve(
            centered.T @ centered + 1e-3 * np.eye(5, dtype=np.float32), centered.T
        ).T
    )
    np.testing.assert_array_equal(project_controls(m, b), expected)
    with pytest.raises(ValueError):
        project_controls(m[:, :19], b)
    with pytest.raises(ValueError):
        project_controls(m * np.nan, b)


def test_sources_preserve_training_recipe_and_fail_closed():
    """Each arm changes source only, not temperatures or response targets."""
    _, _, preset = fixture()
    for mode in ("observed_effect", "matched_control", "identity_only"):
        c = source_candidate(preset, mode)
        assert c.settings.model_dump() == preset["candidate"]["settings"]
        assert c.mse_ratio == 0.1 and c.teacher_multiplier == 1.4
    with pytest.raises(ValueError):
        source_candidate(preset, "typo")
    preset["candidate"]["settings"]["training_temperature"] = 0.041
    with pytest.raises(ValueError):
        source_candidate(preset, "observed_effect")
