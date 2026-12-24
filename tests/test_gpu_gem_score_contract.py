"""Same-GEM score receipts retain named native Pearson-delta observations."""

import hashlib
import json
from typing import Any

import pytest
from viper._metric_call import execute_bound, prepare
from viper.metrics import measure

from experiments.rico_information.gpu_gem_score_run import (
    identify_historical_scores,
    reported_pearson_delta,
    score_fields,
)


def row(seed: int) -> dict[str, Any]:
    return {
        "metric_id": "pearson_delta",
        "seed": seed,
        "epoch": 16,
        "results": {
            "tune": {"same_gem": 0.66, "unrestricted_ot": 0.67, "difference": -0.01},
            "hold": {"same_gem": 0.62, "unrestricted_ot": 0.63, "difference": -0.01},
        },
    }


def test_named_observation_preserves_all_seeds_and_splits():
    values = score_fields([row(123465), row(123466)], (123465, 123466))
    assert len(values) == 12
    assert values["seed_123465_hold_same_gem"] == 0.62
    assert values["seed_123466_tune_unrestricted_ot"] == 0.67
    metric = measure(reported_pearson_delta)
    assert (
        getattr(metric.implementation, "__viper_metric__").metric_id == "pearson_delta"
    )
    observed = execute_bound(
        prepare(reported_pearson_delta, (tuple(values.items()),), {})
    )
    assert dict(observed.fields) == values
    assert observed.evidence.status == "native"


@pytest.mark.parametrize("invalid", (None, "mse"))
def test_anonymous_or_wrong_metric_is_rejected(invalid: str | None) -> None:
    report = row(123464)
    report["metric_id"] = invalid
    with pytest.raises(ValueError, match="Pearson-delta"):
        score_fields([report], (123464,))


def test_legacy_metric_identity_requires_exact_receipt_hash():
    legacy = row(123464)
    del legacy["metric_id"]
    raw = json.dumps([legacy]).encode()
    digest = hashlib.sha256(raw).hexdigest()
    assert (
        identify_historical_scores(raw, digest, (123464,))[0]["metric_id"]
        == "pearson_delta"
    )
    with pytest.raises(ValueError, match="differs"):
        identify_historical_scores(raw + b" ", digest, (123464,))
