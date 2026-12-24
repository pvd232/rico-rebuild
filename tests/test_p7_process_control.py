"""The locked-zero control leaves the six-field model dimensions unchanged."""

from types import SimpleNamespace

import pytest
import torch

from rico.domain.mil.decoder import FixedBasisDecoder
from rico.domain.mil.training import accumulate_program_gain, finish_program_gain
from rico.experiments.p7_process_control import control_config
from rico.stages.mil.config import MILTrainConfig


def test_control_changes_only_process_enabled():
    on = control_config("learned_g", True, 123465)
    off = control_config("learned_g", False, 123465)
    assert on.model_dump(exclude={"program_enabled"}) == off.model_dump(
        exclude={"program_enabled"}
    )
    assert on.program_enabled and not off.program_enabled
    with pytest.raises(ValueError):
        MILTrainConfig(program_enabled=False)
    with pytest.raises(ValueError):
        MILTrainConfig(
            program_fields=6, program_routing="relative", program_enabled=False
        )


def test_locked_zero_preserves_predictions_and_excludes_gain_gradient(monkeypatch):
    from rico.domain.mil import training

    basis = torch.linalg.qr(torch.randn(16, 8)).Q
    decoder = FixedBasisDecoder(basis, fields=6, width=8)
    coefficients = torch.randn(4, 8)
    decoder.initialize(coefficients)
    activity = torch.randn(4, 16, 6)
    assert decoder.activity_gain.count_nonzero() == 0
    torch.testing.assert_close(
        decoder(coefficients, activity),
        decoder(coefficients, torch.zeros_like(activity)),
        atol=0,
        rtol=0,
    )
    decoder(coefficients, activity).square().mean().backward()
    gain = decoder.activity_gain
    assert gain.grad is not None
    total = torch.zeros_like(gain)
    accumulate_program_gain(gain, total, 4, False)
    assert gain.grad is None and total.count_nonzero() == 0
    optimizer = torch.optim.Adam([gain], lr=0.1)
    monkeypatch.setattr(
        training, "constrain", lambda model: model.shared_decoder.constrain()
    )
    finish_program_gain(
        SimpleNamespace(shared_decoder=decoder), optimizer, total, 1.0, False
    )
    assert gain.count_nonzero() == 0 and not optimizer.state
    torch.testing.assert_close(
        decoder(coefficients, activity),
        decoder(coefficients, torch.zeros_like(activity)),
        atol=0,
        rtol=0,
    )
