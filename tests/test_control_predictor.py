"""Observe FIT-only response shifts and reject reordered control coordinates."""

from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.control_predictor import (
    build_control_components,
    build_control_shift_baselines,
)
from rico.domain.control_state import PerturbationSplitOrder
from tests.stage_inputs import LocalInput


@pytest.mark.parametrize("clusters", [3, 64])
def test_control_shift_ignores_tune_truth_and_checks_family_order(
    tmp_path: Path,
    clusters: int,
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
    probabilities = np.eye(clusters, dtype=np.float32)[:2]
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
        cluster_decoder=np.eye(clusters, 2, dtype=np.float32),
        **{"mlp.layers.0.weight": np.ones((2, 64), np.float32)},
    )
    populations = tmp_path / "populations.npz"
    truth = np.arange(9, dtype=np.float32).reshape(3, 3)
    residuals = np.ones_like(truth)

    write_population = partial(
        np.savez,
        populations,
        perturbation_labels=np.array(partitions.fit + partitions.tune),
        global_control_truth=truth,
        residuals=residuals,
    )
    fit = partial(
        build_control_components,
        family=LocalInput(family),
        distribution=LocalInput(distribution),
        populations=LocalInput(populations),
        partitions=partitions,
        device="cpu",
    )

    write_population()
    first = fit()
    components = tmp_path / "components.pt"
    torch.save(first, components)
    baselines = build_control_shift_baselines(
        components=LocalInput(components),
        family=family,
        populations=populations,
        partitions=partitions,
        device="cpu",
    )
    for name, baseline in baselines.items():
        assert baseline["correction_method"] == name
        for key in ("control", "control_model"):
            reference_values, baseline_values = first[key], baseline[key]
            assert isinstance(reference_values, dict)
            assert isinstance(baseline_values, dict)
            for split, value in reference_values.items():
                assert torch.equal(value, baseline_values[split])
    for key in ("shift", "hopfield_shift"):
        zero_values = baselines["zero"][key]
        assert isinstance(zero_values, dict)
        for value in zero_values.values():
            assert torch.count_nonzero(value) == 0
    direct_design = np.column_stack(
        (family_rows["family64_fit"].astype(np.float64), np.ones(2))
    )
    direct_penalty = np.diag([100.0] * 64 + [0.0])
    direct_expected = np.linalg.solve(
        direct_design.T @ direct_design + direct_penalty,
        direct_design.T @ (truth[:2] - residuals[:2]),
    )
    direct_beta = baselines["direct_ridge"]["shift_beta"]
    assert isinstance(direct_beta, torch.Tensor)
    np.testing.assert_allclose(
        direct_beta.numpy(),
        direct_expected,
        rtol=1e-12,
        atol=1e-12,
    )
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
    write_population()
    second = fit()
    second_baselines = build_control_shift_baselines(
        components=LocalInput(components),
        family=family,
        populations=populations,
        partitions=partitions,
        device="cpu",
    )
    second_direct_beta = second_baselines["direct_ridge"]["shift_beta"]
    assert isinstance(second_direct_beta, torch.Tensor)
    assert torch.equal(direct_beta, second_direct_beta)
    second_beta = second["shift_beta"]
    assert isinstance(second_beta, torch.Tensor)
    assert torch.equal(beta, second_beta)
    family_rows["perts_fit"] = np.array(["B", "A"])
    np.savez(family, **family_rows)
    with pytest.raises(ValueError, match="Family64 perturbation order"):
        fit()
