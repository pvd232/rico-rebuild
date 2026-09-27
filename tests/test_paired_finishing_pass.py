"""Validate the bounded finishing recipes, architecture and selection rules."""

import json
from pathlib import Path

import pytest

from rico.research.response_objective.paired_finishing_pass import (
    SPLITS,
    candidates,
    choose_replacement,
)


def test_exact_five_recipes_and_thirty_fits() -> None:
    """The approved panel is fixed at five recipes, two splits and three seeds."""
    panel = candidates()
    assert [c.name for c in panel] == [
        "baseline",
        "mse_half",
        "mse_double",
        "teacher_less_soft",
        "training_warmer",
    ]
    assert len(panel) * len(SPLITS) * 3 == 30
    assert [c.mse_ratio for c in panel] == [0.1, 0.05, 0.2, 0.1, 0.1]
    assert [c.teacher_multiplier for c in panel] == [1.4, 1.4, 1.4, 1.2, 1.4]
    assert [c.settings.training_temperature for c in panel] == [0.041] * 4 + [0.065]


def test_every_arm_keeps_response_only_decoded_keys() -> None:
    """Do not reintroduce donor identity, control-derived keys or another architecture."""
    for c in candidates():
        assert c.donor_family_scale == 0 and c.key_geometry == "decoded_white"
        assert c.key_scale == 1 and c.query_weight_power == 0
        assert c.correlation_ratio == 0 and c.deployment_ratio == 0
        assert c.settings.hidden_dim == 384 and c.settings.latent_dim == 128
        assert c.settings.epochs == 180 and c.settings.mse_warmup_updates == 0
        assert not c.extended_retrieval


def test_exactly_one_lever_changes() -> None:
    """Each alternative has one top-level intervention relative to baseline."""
    baseline = candidates()[0].model_dump(exclude={"name"})
    for c in candidates()[1:]:
        altered = c.model_dump(exclude={"name"})
        assert sum(altered[k] != value for k, value in baseline.items()) == 1


def test_baseline_equals_user_adopted_configuration() -> None:
    """The replay's baseline must equal the accepted original recipe, not a surrogate."""
    root = Path(__file__).resolve().parents[1]
    accepted = json.loads(
        (
            root / "provenance/response_objective/original_split_final/accepted.json"
        ).read_text()
    )
    expected = dict(accepted["candidate"])
    expected.pop("name")
    assert candidates()[0].model_dump(exclude={"name"}) == expected
    assert accepted["shift_scale"] == 1.0


def test_replacement_uses_validation_and_keeps_incumbent_on_tie() -> None:
    """No test metric participates; non-improving panels cannot replace the prior preset."""
    assert not choose_replacement({"baseline": 0.6, "other": 0.6}, 0.6)[
        "replace_incumbent"
    ]
    assert (
        choose_replacement({"baseline": 0.6, "other": 0.61}, 0.6)["panel_winner"]
        == "other"
    )
    assert choose_replacement({"baseline": 0.6, "other": 0.61}, 0.6)[
        "replace_incumbent"
    ]
    assert not choose_replacement({"baseline": 0.6}, 0.61)["replace_incumbent"]
    with pytest.raises(ValueError):
        choose_replacement({"baseline": float("nan")}, 0.6)
    with pytest.raises(ValueError):
        choose_replacement({}, 0.6)
