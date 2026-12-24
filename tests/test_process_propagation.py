"""Causal direction, identity geometry and explicit P7 experiment contracts."""

import numpy as np
import pytest
import torch

from rico.domain.mil.config import ModelConfig
from rico.domain.mil.process_propagation import DirectedProcessPropagation, direct_edges
from rico.domain.mil.programs import SourceProgramEncoder, program_encoder
from rico.experiments.p7_process_ablation import arm_config
from rico.stages.mil.config import MILTrainConfig
from rico.stages.mil.training import training_recipe
from tests.test_p7_native import graph


def edge_graph(edges: list[tuple[int, int, str, int]]) -> dict[str, np.ndarray]:
    data = graph()
    # Explicit activity identities, not arbitrary GO labels or gene nodes.
    extra = np.array([f"v2:functional:gocam:model|activity{i}" for i in range(4)])
    data["state_ids"] = data["process_ids"] = np.concatenate((extra, data["state_ids"]))
    data["process_group"] = np.concatenate((np.arange(4) + 2, data["process_group"]))
    data["seed_node"] += 4
    data.update(
        edge_source=np.array([x[0] for x in edges], dtype=np.int64),
        edge_target=np.array([x[1] for x in edges], dtype=np.int64),
        edge_relation=np.array([x[2] for x in edges], dtype=str),
        edge_sign=np.array([x[3] for x in edges], dtype=np.int64),
        edge_witness=np.array(
            [f"activity-record/{i}" for i in range(len(edges))], dtype=str
        ),
    )
    return data


def transport(
    data: dict[str, np.ndarray], depth: int = 2
) -> DirectedProcessPropagation:
    return DirectedProcessPropagation(data, torch.device("cpu"), depth=depth, alpha=0.5)


def test_identity_does_not_merge_and_singletons_equal_grouped():
    data = graph()
    grouped = SourceProgramEncoder(data, torch.eye(64))
    identity = SourceProgramEncoder(data, torch.eye(64), representation="identity")
    identity.load_state_dict(grouped.state_dict())
    q = torch.arange(3)
    torch.testing.assert_close(
        grouped.activities(q), identity.activities(q), rtol=0, atol=0
    )
    data["process_group"][:] = 0
    grouped = SourceProgramEncoder(data, torch.eye(64))
    identity = SourceProgramEncoder(data, torch.eye(64), representation="identity")
    assert grouped.U.shape == (6, 32)
    assert identity.U.shape == (12, 32)
    assert identity.A.shape == grouped.A.shape == (64, 192)
    assert identity.activities(q).shape == (3, 12)


def test_two_hop_sign_direction_and_incoming_normalization():
    data = edge_graph(
        [
            (0, 1, "RO_0002629", 1),
            (0, 1, "RO_0002629", 1),  # redundant witnesses must not inflate influence
            (1, 2, "RO_0002630", -1),
            (3, 1, "RO_0002630", -1),
            (2, 0, "RO_0002413", 0),  # provides input but no signed reverse edge
            (2, 3, "RO_0002411", 0),  # unsigned precedence
        ]
    )
    s, t, w = direct_edges(data)
    np.testing.assert_array_equal(s, [0, 1, 3])
    np.testing.assert_array_equal(t, [1, 2, 1])
    np.testing.assert_array_equal(w, [0.5, -1, -0.5])
    seed = torch.zeros(2, 16)
    seed[0, 0] = 1
    seed[1, 2] = 1
    seed.requires_grad_()
    output = transport(data)(seed)
    expected = seed.detach().clone()
    expected[0, 1] = 0.25
    expected[0, 2] = -0.125
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    output.square().sum().backward()
    assert seed.grad is not None and torch.isfinite(seed.grad).all()


def test_zero_unsupported_edges_preserve_identity_exactly():
    data = edge_graph([(0, 1, "RO_0002413", 0), (1, 2, "RO_0002411", 0)])
    a = SourceProgramEncoder(data, torch.eye(64), representation="identity")
    b = SourceProgramEncoder(data, torch.eye(64), representation="identity", depth=2)
    b.load_state_dict(a.state_dict())
    rows = torch.arange(3)
    torch.testing.assert_close(a.states(rows), b.states(rows), rtol=0, atol=0)
    torch.testing.assert_close(a.activities(rows), b.activities(rows), rtol=0, atol=0)
    empty = edge_graph([])
    assert torch.equal(transport(empty)(torch.eye(16)), torch.eye(16))


def test_two_hops_on_cycle_terminate_without_infinite_recursion():
    data = edge_graph([(0, 1, "RO_0002630", -1), (1, 0, "RO_0002630", -1)])
    seed = torch.zeros(1, 16)
    seed[0, 0] = 1
    expected = seed.clone()
    expected[0, 0] = 1.25
    expected[0, 1] = -0.5
    torch.testing.assert_close(transport(data)(seed), expected)
    assert float(transport(data)(seed).abs().max()) <= 1 + 0.5 + 0.25


def test_signed_predicates_fail_closed_and_graph_missing_not_silently_empty():
    with pytest.raises(ValueError, match="disagrees"):
        direct_edges(edge_graph([(0, 1, "RO_0002413", 1)]))
    with pytest.raises(ValueError, match="activity-level"):
        direct_edges(edge_graph([(0, 5, "RO_0002629", 1)]))
    with pytest.raises(ValueError, match="Contradictory"):
        direct_edges(edge_graph([(0, 1, "RO_0002629", 1), (0, 1, "RO_0002630", -1)]))
    with pytest.raises(ValueError, match="declared"):
        transport(graph())


def test_matched_arm_declaration_and_stage_configuration():
    configs = [arm_config(arm) for arm in ("grouped", "identity", "causal")]
    assert all(
        c.seed == 123465 and c.program_fields == 6 and c.program_routing == "fixed"
        for c in configs
    )
    assert all(
        (c.minimum_passes, c.plateau_patience, c.predictor_passes) == (8, 5, 32)
        for c in configs
    )
    assert [c.propagation_depth for c in configs] == [0, 0, 2]
    assert [c.process_representation for c in configs] == [
        "grouped",
        "identity",
        "identity",
    ]
    for c in configs:
        recipe = training_recipe(c)
        assert recipe.propagation_depth == c.propagation_depth
        assert recipe.architecture.process_representation == c.process_representation
    with pytest.raises(ValueError, match="six-field"):
        MILTrainConfig(process_representation="identity")
    with pytest.raises(ValueError, match="distinct process"):
        MILTrainConfig(program_fields=6, propagation_depth=1)
    config = ModelConfig(program_fields=6, process_representation="identity")
    model = program_encoder(graph(), torch.eye(64), 32, config, query_width=128)
    assert model.U.shape == (12, 32)


def test_batched_source_readout_preserves_value_and_gradient():
    torch.manual_seed(11)
    program = SourceProgramEncoder(graph(), torch.eye(64), representation="identity")
    with torch.no_grad():
        program.U.normal_()
        program.A.normal_()
        program.constrain()
    q = torch.arange(3)
    activity = program.activities(q)
    raw = torch.stack(
        [
            (a @ u) @ v.T
            for a, u, v in zip(
                activity.split(program.sizes, 1),
                program.U.split(program.sizes, 0),
                program.gene_basis().chunk(6, 1),
                strict=True,
            )
        ],
        dim=-1,
    )
    expected = raw / torch.maximum(
        raw.square().mean(1, keepdim=True).clamp_min(1e-20).sqrt(), program.field_scale
    )
    actual = program(q)
    torch.testing.assert_close(actual, expected)
    weights = torch.randn_like(actual)
    params = (program.U, program.A, program.activities_encoder.seed_logits)
    first = torch.autograd.grad((expected * weights).sum(), params)
    second = torch.autograd.grad((actual * weights).sum(), params)
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
