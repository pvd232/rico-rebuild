"""Source-separated process readout, routing and standard MIL integration."""

import math
from typing import cast

import numpy as np
import pytest
import torch

from rico.domain.mil.config import ModelConfig
from rico.domain.mil.decoder import FixedBasisDecoder
from rico.domain.mil.inference import program_predict
from rico.domain.mil.model import initialize_program
from rico.domain.mil.process_diagnostics import process_interventions
from rico.domain.mil.programs import (
    PROCESS_SOURCES,
    SourceProgramEncoder,
    process_sources,
    program_encoder,
)
from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval
from rico.stages.mil.config import MILTrainConfig
from rico.stages.mil.training import training_recipe


def graph():
    # The identical group identifiers in distinct source families must not pool.
    states = np.array([p + str(i) for p in PROCESS_SOURCES for i in range(2)])
    return dict(
        state_ids=states,
        process_ids=states,
        process_group=np.tile([0, 1], 6),
        hgnc_ids=np.array(["a", "b", "c"]),
        seed_query=np.tile([0, 1, 2], 6),
        seed_node=np.repeat(np.arange(6) * 2, 3) + np.tile([0, 1, 0], 6),
        seed_role=np.tile([0, 2, 3], 6),
        seed_value=np.ones(18, dtype=np.float32),
    )


def test_source_separation_and_historical_state_shape():
    model = SourceProgramEncoder(graph(), torch.eye(64), routing="historical_sigmoid")
    assert model.sizes == (2,) * 6
    assert model.activities_encoder.seed_logits.shape == (6, 7)
    torch.testing.assert_close(
        model.activities(torch.arange(3)),
        torch.tensor([[-1.0, 0], [0, 1], [-1, 0]]).repeat(1, 6),
    )
    with torch.no_grad():
        # Changing one source role cannot change another source's seeded state.
        before = model.states(torch.arange(3))
        model.activities_encoder.seed_logits[2, 0] = 4
        difference = model.states(torch.arange(3)) - before
        assert (
            difference[:, :4].count_nonzero() == difference[:, 6:].count_nonzero() == 0
        )
        assert difference[:, 4:6].count_nonzero() > 0
    state = model.state_dict()
    assert {k: tuple(v.shape) for k, v in state.items()} == {
        "U": (12, 32),
        "A": (64, 192),
        "basis": (64, 64),
        "field_scale": (6,),
        "activities_encoder.seed_logits": (6, 7),
        "gate.0.weight": (128,),
        "gate.0.bias": (128,),
        "gate.1.weight": (32, 128),
        "gate.1.bias": (32,),
        "gate.3.weight": (6, 32),
        "gate.3.bias": (6,),
    }
    logits = model.gate_logits(torch.randn(3, 128))
    assert logits is not None
    torch.testing.assert_close(logits, torch.full((3, 6), math.log(9.0)))


def test_fields_match_independent_rank32_formula():
    torch.manual_seed(3)
    program = SourceProgramEncoder(graph(), torch.eye(64))
    with torch.no_grad():
        program.U.normal_()
        program.A.normal_()
        program.constrain()
    rows = torch.arange(3)
    a = program.activities(rows)
    raw = torch.stack(
        [
            (x @ u) @ v.T
            for x, u, v in zip(
                a.split(program.sizes, 1),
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
    torch.testing.assert_close(program(rows), expected, rtol=0, atol=0)
    program(rows).square().sum().backward()
    assert program.U.grad is not None and program.A.grad is not None
    assert program.activities_encoder.seed_logits.grad is not None


def test_fit_initialization_matches_two_step_reference():
    program = SourceProgramEncoder(graph(), torch.eye(64))
    targets = torch.randn(3, 64, generator=torch.Generator().manual_seed(17))
    initialize_program(program, targets, 32)
    for a, u, v in zip(
        program.activities(torch.arange(3)).split(program.sizes, 1),
        program.U.split(program.sizes, 0),
        program.A.chunk(6, 1),
        strict=True,
    ):
        a64, y64 = a.double(), targets[:, :32].double()
        rate = torch.linalg.eigvalsh(a64 @ a64.T)[-1].reciprocal()
        w = rate * (a64.T @ y64)
        w = (w + rate * (a64.T @ (y64 - a64 @ w))).float()
        w /= torch.linalg.eigvalsh(w.T @ w)[-1].clamp_min(0).sqrt()
        torch.testing.assert_close(u, w)
        torch.testing.assert_close(v, torch.eye(64)[:, :32])
    assert bool((program.field_scale > 0).all())


class FixtureModel(PriorWeightedDonorRetrieval):
    def __init__(self, activity: SourceProgramEncoder) -> None:
        # This fixture exercises only the declared decoder interface; no graph query.
        torch.nn.Module.__init__(self)
        self.activity = activity
        self.shared_decoder = FixedBasisDecoder(torch.eye(64), 6)


def test_relative_route_neutral_and_diagnostic_intervention():
    torch.manual_seed(71)
    fixed = SourceProgramEncoder(graph(), torch.eye(64))
    relative = SourceProgramEncoder(graph(), torch.eye(64), routing="relative")
    initialize_program(fixed, torch.randn(3, 64), 32)
    relative.load_state_dict(fixed.state_dict(), strict=False)
    f, r = FixtureModel(fixed), FixtureModel(relative)
    c, q, ids = torch.randn(3, 64), torch.randn(3, 128), torch.arange(3)
    f.shared_decoder.initialize(c)
    with torch.no_grad():
        f.shared_decoder.activity_gain.copy_(
            torch.tensor([0.1, -0.2, 0.1, 0.3, 0.2, -0.1])
        )
        f.shared_decoder.constrain()
        r.shared_decoder.load_state_dict(f.shared_decoder.state_dict())
        baseline = program_predict(f, c, ids)
        routed = program_predict(r, c, ids, query=q)
        torch.testing.assert_close(routed, baseline, rtol=2e-5, atol=2e-6)
        audit = process_interventions(
            r, c, ids, q, torch.randn(3, 64), torch.zeros(3, 64)
        )
        torch.testing.assert_close(audit.constant, audit.score, rtol=2e-5, atol=2e-6)
        assert audit.without.shape == audit.support.shape == (3, 6)
    routed = program_predict(r, c, ids, query=q)
    routed.square().sum().backward()
    assert relative.gate is not None
    last = cast(torch.nn.Linear, relative.gate[-1])
    assert last.weight.grad is not None
    assert last.weight.grad.abs().sum() > 0
    assert last.bias is not None and last.bias.grad is not None


def test_config_selection_and_invalid_graph():
    assert MILTrainConfig().program_fields == 1
    config = MILTrainConfig(program_fields=6, program_routing="relative")
    arch = training_recipe(config).architecture
    assert arch == ModelConfig(program_fields=6, program_routing="relative")
    assert isinstance(
        program_encoder(graph(), torch.eye(64), 32, arch, query_width=128),
        SourceProgramEncoder,
    )
    with pytest.raises(ValueError, match="requires six"):
        MILTrainConfig(program_routing="relative")
    bad = graph()
    bad["state_ids"][0] = "unknown"
    with pytest.raises(ValueError, match="known source"):
        process_sources(bad)
