"""FIT exclusion preserves all held-out identity axes."""

import json
from pathlib import Path

import pytest

from rico.domain.mil.fit_folds import fold_partition, validate_fold
from rico.experiments.fit_retention import ARMS, SOURCE_REPORT, retained_membership

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("fold", range(3))
def test_filter_membership(fold: int) -> None:
    axis = json.loads(
        (ROOT / "experiments/graph_diagnostics/fit_fold_axis.json").read_text()
    )
    published = set(
        json.loads((ROOT / "configs/inputs/txpert_partition.json").read_text())["fit"]
    )
    partition = fold_partition(axis, fold)
    extra = [p for p in partition["fit"] if p not in published]
    values = {p: i / len(extra) for i, p in enumerate(extra)}
    packet = dict(
        fold=fold,
        fit=partition["fit"],
        source_report_sha256=SOURCE_REPORT,
        reliability=values,
    )
    for arm in ARMS:
        retained = retained_membership(packet, published, fold, arm)
        excluded = [p for p in partition["fit"] if p not in retained]
        filtered = {
            **partition,
            "fit": list(retained),
            "hold": partition["hold"] + excluded,
        }
        assert set(retained) >= set(partition["fit"]) & published
        assert len(set(retained) - published) == (
            0 if arm == "published" else (len(extra) + 1) // 2
        )
        assert (
            validate_fold(filtered, fold, partition["fit"])
            == len(partition["hold"]) - 354
        )
        with pytest.raises(ValueError):
            validate_fold(filtered, fold)
        with pytest.raises(ValueError):
            validate_fold(
                {**filtered, "hold": filtered["hold"][:-1]}, fold, partition["fit"]
            )
        if arm == "top_half":
            assert set(retained) - published == set(extra[-((len(extra) + 1) // 2) :])
    with pytest.raises(ValueError):
        retained_membership(
            {**packet, "reliability": {**values, partition["tune"][0]: 1}},
            published,
            fold,
            "top_half",
        )
