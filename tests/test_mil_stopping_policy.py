"""Business cases for the user-requested no-minimum, max-32 TUNE policy."""

from collections.abc import Sequence
from types import SimpleNamespace

from rico.domain.mil.stopping import stop_reason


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
