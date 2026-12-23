"""Consumer boundaries for frozen source removal."""

from unittest.mock import patch

import torch

from rico.domain.mil.inputs import PreparedResponseData
from tests.mil_fixtures import dependency_state, prepared_episodes


def test_student_removal_retains_teacher_graph_control_and_noise():
    n = 4
    rows = torch.arange(n)
    family = torch.arange(n * 64, dtype=torch.float32).reshape(n, 64)
    data = PreparedResponseData(
        response_deltas=torch.zeros(n, 3),
        fit_truth=torch.zeros(n, 3),
        fit_loss_targets=torch.zeros(n, 3),
        identity=torch.cat((family, torch.ones(n, 112)), dim=1),
        split_rows={"fit": rows},
        perturbations={"fit": ["a", "b", "c", "d"]},
        gene_ids=["x", "y", "z"],
        episodes=prepared_episodes(),
        templates={},
        mechanism_graph={},
        normalized_responses=torch.zeros(n, 3),
        gene_mse_scale=torch.tensor(1.0),
        interaction_scalar=1.0,
        offsets={"fit": 0},
    )
    state = dependency_state(n, 3, 2)
    state.update(
        family=family,
        control={"fit": torch.ones(n, 64)},
        memory=torch.zeros(n, 2),
        basis=torch.zeros(3, 2),
        memory_mean=torch.zeros(2),
        memory_std=torch.ones(2),
        shift={"fit": torch.zeros(n, 3)},
        reliability=torch.ones(n),
        reliability_raw=torch.ones(n),
        keys=torch.zeros(n, 128),
    )
    teacher = data.fit_view(state)["identity"].clone()
    state["student_family"] = family * 0.2
    with patch.object(
        PreparedResponseData, "install_graph", autospec=True, return_value={}
    ) as graph:
        env = data.environment(state)
    assert torch.equal(env.context["student_features"]["fit"][:, :64], family * 0.2)
    assert torch.equal(env.fit["identity"], teacher)
    assert graph.call_args.args[1]["family"] is family
    assert env.shifts is state["shift"]
    assert "student_family_noise_std" in env.context
    assert torch.equal(
        env.context["student_family_noise_std"], family.std(0, unbiased=False)
    )
