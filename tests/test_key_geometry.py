"""Check physical key geometry, normalization and original-key parity."""

import numpy as np
import torch

from rico.research.response_objective.key_geometry import build_key_geometry
from rico.research.response_objective.study import key_projection
from rico.research.response_objective.validation_search import Candidate, bind


def test_coefficient_whitening_reproduces_original():
    """The declared default is the same uncentered SVD and FIT normalization."""
    rng = np.random.default_rng(715)
    c = rng.normal(size=(80, 70)).astype(np.float32)
    b = rng.normal(size=(100, 70)).astype(np.float32)
    expected, _ = key_projection(c)
    actual, _ = build_key_geometry(c, b, "coefficient_white")
    np.testing.assert_array_equal(actual, expected)


def test_decoded_metric_matches_centered_gene_inner_products():
    """Metric coordinates preserve the full decoded Pearson geometry before truncation."""
    rng = np.random.default_rng(71)
    c = rng.normal(size=(20, 8)).astype(np.float32)
    b = rng.normal(size=(30, 8)).astype(np.float32)
    key, transform = build_key_geometry(c, b, "decoded_rms", dimensions=4)
    actual = c @ transform["metric_map"]
    decoded = c.astype(np.float64) @ b.astype(np.float64).T
    decoded -= decoded.mean(1, keepdims=True)
    np.testing.assert_allclose(
        actual @ actual.T, decoded @ decoded.T, rtol=2e-5, atol=2e-4
    )
    np.testing.assert_allclose(np.mean(key.astype(np.float64) ** 2), 0.2**2, rtol=1e-5)
    assert key.shape == (20, 4)


def test_donor_family_scaling_leaves_query_identity_unchanged():
    """Removing donor Family64 is distinct from removing query identity."""
    f = torch.ones(3, 64)
    data = {
        "keys": {"observed_effect_svd64": f.clone()},
        "family_fit": f,
        "values": torch.ones(3, 10),
    }
    local = bind(data, Candidate(name="response_only", donor_family_scale=0))
    assert torch.count_nonzero(local["donor_family_fit"]) == 0
    assert local["family_fit"] is f and torch.count_nonzero(f) == 192


def test_scaled_donor_trace_and_prediction_are_identical():
    """Both fit-time tracing and inference consume the same overridden donor block."""
    from rico.domain.hopfield.model import HopfieldEncoder
    from rico.research.response_objective.retrieval import calibrated_weights
    from rico.research.response_objective.study import forward_trace, predict

    torch.manual_seed(913)
    model = HopfieldEncoder(192, 32, 16).eval()
    key = torch.randn(5, 64)
    data = {
        "family_fit": torch.randn(5, 64),
        "family_tune": torch.randn(3, 64),
        "donor_family_fit": torch.randn(5, 64) * 0.5,
        "values": torch.randn(5, 17),
        "shift_tune": torch.randn(3, 17),
    }
    policy = {"topk": 5, "regime": "fixed_040"}
    sim, nodes = forward_trace(model, data, key, "tune")
    expected = calibrated_weights(sim, policy) @ data["values"] + data["shift_tune"]
    actual = predict(model, data, key, "tune", policy)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(nodes["key_input"][:, 128:], data["donor_family_fit"])
    torch.testing.assert_close(nodes["query_input"][:, 128:], data["family_tune"])
