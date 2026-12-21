"""Business cases for the user-requested no-minimum, max-32 TUNE policy."""

from collections.abc import Sequence
from types import SimpleNamespace

import torch

from rico.domain.mil.optimization import schedule_rates
from rico.domain.mil.settings import PredictorUpdates, TuneThresholds
from rico.domain.mil.stopping import learning_rate_multiplier, stop_reason


def recipe():
    return SimpleNamespace(
        minimum_passes=0, plateau_patience=3, negative_margin=0.003, reference_curve=()
    )


def first_stop(curve: Sequence[float]) -> int | None:
    return next(
        (n for n in range(1, len(curve) + 1) if stop_reason(curve[:n], recipe())), None
    )


def test_stationary_tune_stops_after_three_nonimproving_passes():
    assert first_stop([0.66] * 32) == 4
    assert stop_reason([0.66] * 4, recipe()) == "tune_plateau"


def test_late_meaningful_gain_gets_three_more_passes():
    curve = [0.66 + 0.0002 * i for i in range(15)] + [0.6628] * 17
    assert first_stop(curve) == 18


def test_continuing_meaningful_improvement_uses_full_budget():
    assert first_stop([0.66 + 0.0002 * i for i in range(32)]) is None


def test_tiny_noise_does_not_extend_a_plateau():
    assert first_stop([0.66, 0.66001] * 16) == 4


def test_small_tune_improvement_can_extend_training() -> None:
    curve = [0.66, 0.66, 0.66, 0.66005]
    assert stop_reason(curve, recipe()) == "tune_plateau"
    assert (
        stop_reason(curve, recipe(), TuneThresholds(plateau_improvement=0.00001))
        is None
    )


def test_schedule_scales_initial_learning_rate_after_restore() -> None:
    settings = PredictorUpdates(constant_passes=2, final_rate_fraction=0.25)
    parameter = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([parameter], lr=0.2)
    assert learning_rate_multiplier(2, 4, settings) == 1.0
    schedule_rates(opt, learning_rate_multiplier(3, 4, settings))
    restored = torch.optim.Adam([parameter])
    restored.load_state_dict(opt.state_dict())
    schedule_rates(restored, learning_rate_multiplier(4, 4, settings))
    assert restored.param_groups[0]["lr"] == 0.05
