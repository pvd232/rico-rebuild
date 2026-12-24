"""Exact split restriction and source intent for the current learned-G model."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from rico.domain.mil.inputs import PreparedResponseData
from rico.domain.mil.learned_identity import published_fit
from rico.experiments.p7_published_fit import check_restricted_manifest
from rico.stages.mil.published_fit import (
    ATLAS_SHA,
    CELL_RESIDUAL_SHA,
    PARENT_BANK,
    PARENT_MANIFEST,
    PARTITION_SHA,
    POPULATION_SHA,
    partition_rows,
    read_partition,
)


def test_exact_published_partition_and_extra_context():
    raw = Path("configs/inputs/txpert_partition.json").read_bytes()
    partition = read_partition(raw)
    extras = [f"EXTRA_{i}" for i in range(970)]
    old = dict(
        fit=extras + list(partition.fit),
        tune=list(partition.tune),
        hold=list(partition.hold),
    )
    perts, order = partition_rows(old, partition)
    assert perts["fit"] == list(partition.fit)
    assert perts["hold"] == list(partition.hold) + extras
    np.testing.assert_array_equal(order[:733], np.arange(970, 1703))
    np.testing.assert_array_equal(np.sort(order), np.arange(2057))
    data = cast(PreparedResponseData, SimpleNamespace(perturbations=perts))
    assert published_fit(data)
    data.perturbations["fit"][0] = "AUGMENTED"
    with pytest.raises(ValueError, match="membership"):
        published_fit(data)
    with pytest.raises(ValueError, match="file"):
        read_partition(raw + b" ")
    old["fit"][-1] = "AUGMENTED"
    with pytest.raises(ValueError, match="contained"):
        partition_rows(old, partition)


def test_restricted_manifest_rejects_full_or_wrong_source():
    m = dict(
        scope=dict(
            fit=733,
            tune=82,
            scored_hold=272,
            context_only=970,
            hold=1242,
            published_fit_membership_sha256=PARTITION_SHA,
            hold_outcomes_in_training_inputs=False,
        ),
        source_sha256=dict(
            partitions=PARTITION_SHA,
            parent_manifest=PARENT_MANIFEST,
            parent_response_data=PARENT_BANK,
            population_responses=POPULATION_SHA,
            residual_atlas=ATLAS_SHA,
            cell_residuals=CELL_RESIDUAL_SHA,
        ),
        files=dict(response_data=dict(sha256="a" * 64)),
    )
    check_restricted_manifest(m)
    m["scope"]["fit"] = 1703
    with pytest.raises(ValueError, match="intent"):
        check_restricted_manifest(m)
    m["scope"]["fit"] = 733
    m["files"]["response_data"]["sha256"] = PARENT_BANK
    with pytest.raises(ValueError, match="intent"):
        check_restricted_manifest(m)
