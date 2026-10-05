"""Observe FIT-only response shifts and reject reordered control coordinates."""

from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.control_predictor import build_control_components
from rico.domain.control_state import PerturbationSplitOrder


def test_control_shift_ignores_tune_truth_and_checks_family_order(
    tmp_path: Path,
) -> None:
    """Changing withheld response means cannot change a fitted response shift."""
    partitions = PerturbationSplitOrder(fit=("A", "B"), tune=("T",), hold=("H",))
    family = tmp_path / "family.npz"
    family_rows = {
        "perts_fit": np.array(partitions.fit),
        "perts_tune": np.array(partitions.tune),
        "perts_hold": np.array(partitions.hold),
        "family64_fit": np.ones((2, 64), np.float32),
        "family64_tune": np.ones((1, 64), np.float32),
        "family64_hold_proxy": np.ones((1, 64), np.float32),
    }
    np.savez(family, **family_rows)
    distribution = tmp_path / "distribution.npz"
    probabilities = np.eye(64, dtype=np.float32)[:2]
    observed = 2 * np.eye(2, dtype=np.float32)
    np.savez(
        distribution,
        perts_fit=np.array(partitions.fit),
        perts_tune=np.array(partitions.tune),
        perts_hold=np.array(partitions.hold),
        cluster_probability_fit=probabilities,
        cluster_probability_tune=probabilities[:1],
        cluster_probability_hold=probabilities[1:],
        ctrl19_fit=observed,
        cluster_decoder=np.eye(64, 2, dtype=np.float32),
        **{"mlp.layers.0.weight": np.ones((2, 64), np.float32)},
    )
    populations = tmp_path / "populations.npz"
    truth = np.arange(9, dtype=np.float32).reshape(3, 3)
    residuals = np.ones_like(truth)

    def fit() -> dict[str, object]:
        """Write one controlled response fixture and fit its frozen components."""
        np.savez(
            populations,
            perturbation_labels=np.array(partitions.fit + partitions.tune),
            global_control_truth=truth,
            residuals=residuals,
        )
        return build_control_components(
            family=family,
            distribution=distribution,
            populations=populations,
            partitions=partitions,
            device="cpu",
        )

    first = fit()
    design = np.column_stack((observed.astype(np.float64), np.ones(2)))
    expected = np.linalg.solve(
        design.T @ design + np.diag([100.0, 100.0, 0.0]),
        design.T @ (truth[:2] - residuals[:2]),
    )
    beta = first["shift_beta"]
    assert isinstance(beta, torch.Tensor)
    np.testing.assert_allclose(beta.numpy(), expected, rtol=1e-12, atol=1e-12)
    hopfield_beta = first["hopfield_shift_beta"]
    hopfield_shift = first["hopfield_shift"]
    assert isinstance(hopfield_beta, torch.Tensor)
    assert isinstance(hopfield_shift, dict)
    torch.testing.assert_close(
        hopfield_shift["fit"],
        (torch.from_numpy(design) @ hopfield_beta).float(),
        rtol=0,
        atol=0,
    )
    assert first["perturbations"] == {"fit": ["A", "B"], "tune": ["T"], "hold": ["H"]}
    truth[2] += 10000
    second = fit()
    second_beta = second["shift_beta"]
    assert isinstance(second_beta, torch.Tensor)
    assert torch.equal(beta, second_beta)
    family_rows["perts_fit"] = np.array(["B", "A"])
    np.savez(family, **family_rows)
    with pytest.raises(ValueError, match="Family64 perturbation order"):
        fit()
