"""Preserve identical baseline initialization and project the actual effective factors."""

import numpy as np
import pytest
import torch

from rico.domain.mil.config import ModelConfig
from rico.domain.mil.go_prototypes import GOPrototypeEncoder
from rico.domain.mil.model import initialize_program
from rico.domain.mil.programs import SourceProgramEncoder, spectral
from tests.test_p7_native import graph


def fixture():
    g = graph()
    return {
        **g,
        "prototype_state": np.array([0, 0, 1, 6]),
        "prototype_term": np.array([0, 1, 1, 0]),
        "prototype_weight": np.array([0.5, 0.5, 1.0, 1.0]),
        "prototype_terms": np.array(["GO:0000001", "GO:0000002"]),
    }


def test_zero_prototype_initialization_and_gradient():
    base = SourceProgramEncoder(graph(), torch.eye(64), representation="identity")
    shared = GOPrototypeEncoder(fixture(), torch.eye(64))
    targets = torch.randn(3, 64, generator=torch.Generator().manual_seed(7))
    initialize_program(base, targets, 32)
    initialize_program(shared, targets, 32)
    assert shared.C.count_nonzero() == 0
    for key, value in base.state_dict().items():
        torch.testing.assert_close(value, shared.state_dict()[key], rtol=0, atol=0)
    rows = torch.arange(3)
    torch.testing.assert_close(base(rows), shared(rows), rtol=0, atol=0)
    shared(rows).square().sum().backward()
    assert shared.C.grad is not None and shared.C.grad.abs().sum() > 0
    with torch.no_grad():
        shared.C.normal_()
        shared.U.normal_()
        shared.A.normal_()
        shared.constrain()
    assert spectral(shared.C) < 1.50001
    assert all(spectral(w) < 1.50001 for w in shared.factors().split(shared.sizes, 0))
    assert all(spectral(w) < 1.50001 for w in shared.A.chunk(6, 1))


def test_prototype_requires_individual_enabled_fixed_process():
    with pytest.raises(ValueError):
        ModelConfig(go_prototype=True, program_fields=6).validate()
    with pytest.raises(ValueError):
        ModelConfig(
            go_prototype=True,
            program_fields=6,
            process_representation="identity",
            program_enabled=False,
        ).validate()
    ModelConfig(
        go_prototype=True, program_fields=6, process_representation="identity"
    ).validate()
    bad = fixture()
    bad["prototype_weight"] = np.array([1.0, 0.5, 1.0, 1.0])
    with pytest.raises(AssertionError):
        GOPrototypeEncoder(bad, torch.eye(64))
