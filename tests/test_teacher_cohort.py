import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rico.domain.mil.fit_folds import fold_partition, validate_fold
from rico.domain.mil.tensors import CellPoolPayload
from rico.experiments.fit_retention import SOURCE_REPORT, retained_membership
from rico.experiments.teacher_cohort import mean_pool

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("fold,count", [(0, 610), (1, 597), (2, 593)])
def test_additional_membership(fold: int, count: int) -> None:
    axis = json.loads(
        (ROOT / "experiments/graph_diagnostics/fit_fold_axis.json").read_text()
    )
    published = set(
        json.loads((ROOT / "configs/inputs/txpert_partition.json").read_text())["fit"]
    )
    partition = fold_partition(axis, fold)
    extra = [p for p in partition["fit"] if p not in published]
    receipt = dict(
        fold=fold,
        fit=partition["fit"],
        source_report_sha256=SOURCE_REPORT,
        reliability={p: 0.0 for p in extra},
    )
    retained = retained_membership(receipt, published, fold, "additional")
    assert retained == tuple(extra)
    assert len(retained) == count
    assert not set(retained) & published
    excluded = [p for p in partition["fit"] if p in published]
    filtered = {**partition, "fit": retained, "hold": partition["hold"] + excluded}
    assert (
        validate_fold(filtered, fold, partition["fit"]) == len(partition["hold"]) - 354
    )


def test_mean_pool_preserves_sampling_and_removes_variation():
    cells = CellPoolPayload(
        values=torch.tensor(
            [[1.0, 2.0], [3.0, 6.0], [4.0, 1.0], [8.0, 5.0], [12.0, 9.0]]
        ),
        offsets=torch.tensor([0, 2, 5]),
        farthest={0: torch.tensor([1]), 1: torch.tensor([2, 4])},
    )
    before = cells["values"].clone()
    result = mean_pool(cells)
    torch.testing.assert_close(
        result["values"],
        torch.tensor([[2.0, 4.0], [2.0, 4.0], [8.0, 5.0], [8.0, 5.0], [8.0, 5.0]]),
    )
    torch.testing.assert_close(cells["values"], before)
    assert result["offsets"] is cells["offsets"]
    assert result["farthest"] is cells["farthest"]
    assert torch.equal(mean_pool(result)["values"], result["values"])


def test_mean_pool_rejects_invalid_data():
    cells = CellPoolPayload(
        values=torch.tensor([[1.0], [float("nan")]]),
        offsets=torch.tensor([0, 2]),
        farthest={},
    )
    with pytest.raises(ValueError):
        mean_pool(cells)
    cells["values"] = torch.ones(2, 1)
    cells["offsets"] = torch.tensor([0, 0, 2])
    with pytest.raises(ValueError):
        mean_pool(cells)


def test_aggregate_and_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    from rico.experiments import teacher_cohort_summary as summary
    from rico.experiments.teacher_cohort_figure import cited_values

    axis = json.loads(
        (ROOT / "experiments/graph_diagnostics/fit_fold_axis.json").read_text()
    )
    published = set(
        json.loads((ROOT / "configs/inputs/txpert_partition.json").read_text())["fit"]
    )
    # Pure test fixture, not experiment evidence.
    values = dict(
        published=0.30, full=0.36, additional=0.18, mean_published=0.29, mean_full=0.32
    )

    def test_interval(d: np.ndarray) -> list[float]:
        return [float(d.mean()), float(d.mean())]

    monkeypatch.setattr(summary, "interval", test_interval)
    rows = []
    for fold in range(3):
        v = fold_partition(axis, fold)
        perts = v["hold"][:-354]
        n_published = sum(p in published for p in v["fit"])
        n_extra = len(v["fit"]) - n_published
        for seed in (123464, 123465, 123466):
            for arm in summary.ARMS:
                p = 0 if arm == "additional" else n_published
                a = 0 if arm in ("published", "mean_published") else n_extra
                score = values[arm]
                scope = dict(
                    fit=p + a,
                    tune=82,
                    fit_fold=fold,
                    published_count=p,
                    additional_count=a,
                    retention_arm=arm,
                    original_tune_hold_outcomes_access=False,
                    hold_outcomes_in_training_inputs=False,
                    teacher_observation="repeated_fit_population_mean"
                    if arm.startswith("mean_")
                    else "cell_bag",
                )
                rows.append(
                    dict(
                        run_id=f"{fold}-{seed}-{arm}",
                        fold=fold,
                        seed=seed,
                        arm=arm,
                        report=dict(
                            fold=fold,
                            seed=seed,
                            epoch=10,
                            perts=perts,
                            outer_truth_sha256=f"fold{fold}",
                            original_tune_hold_access=False,
                            outer_pearson=score,
                            inner_pearson=score,
                            measurements={"on": {"pearson": [score] * len(perts)}},
                        ),
                        training=dict(
                            seed=seed,
                            basis_sha256="basis",
                            architecture={"identity_encoder": "learned_g"},
                            fresh_teacher=True,
                            fresh_predictor=True,
                            HOLD_outcome_access=False,
                            selection=dict(split="tune", metric="pearson_delta"),
                            selected_epoch=10,
                            external_preparation=scope,
                        ),
                    )
                )
    result = summary.summarize(axis, published, rows)
    assert result["contrasts"]["interaction"]["value"] == pytest.approx(0.03)
    with pytest.raises(ValueError):
        summary.summarize(axis, published, rows[:-1])
    raw = (
        [result["arms"][arm]["outer"] for arm in summary.ARMS]
        + [
            result["contrasts"][k]["value"]
            for k in ("mil_gain", "mean_gain", "interaction")
        ]
        + result["contrasts"]["interaction"]["interval"]
    )
    citations = {
        key: dict(
            value=value,
            run_id="test-fixture",
            citation={"digest": "1" * 64},
            measurement={"sha256": "2" * 64},
        )
        for key, value in zip(summary.METRIC_IDS, raw, strict=True)
    }
    assert cited_values(citations, result)[0] == "test-fixture"
    citations["cohort_mil_full"]["value"] += 0.01
    with pytest.raises(ValueError):
        cited_values(citations, result)


def test_learned_features_cannot_bypass_native_artifact():
    from viper.authoring import input
    from viper.roles import DataRole

    from rico.experiments.region_alignment import alignment_config
    from rico.plans.mil import declare_training_pipeline

    with pytest.raises(ValueError, match="verified artifact"):
        declare_training_pipeline(
            {
                "g_features": input(
                    "g_features", path="inputs/features.pt", data_role=DataRole.TUNE
                )
            },
            alignment_config(123464, False),
        )


def test_prior_control_crosscheck() -> None:
    from rico.experiments.teacher_cohort_summary import (
        full_control_sources,
        verify_prior_rows,
    )

    prior = json.loads(
        (ROOT / "experiments/fit_retention/evidence/summary.json").read_text()
    )
    row = next(r for r in prior["runs"] if r["arm"] == "full")
    path, training = full_control_sources(ROOT, row["fold"], row["seed"], row["run_id"])
    report = json.loads(path.read_text())
    native = dict(
        original_tune_hold_access=False,
        runs=[
            dict(
                arm="full",
                fold=row["fold"],
                seed=row["seed"],
                run_id=row["run_id"],
                perts=report["perts"],
                per_query=report["measurements"]["on"]["pearson"],
                inner_pearson=report["inner_pearson"],
                outer_pearson=report["outer_pearson"],
                selected_epoch=report["epoch"],
            )
        ],
    )
    rows = [
        dict(
            arm="full",
            fold=row["fold"],
            seed=row["seed"],
            run_id=row["run_id"],
            report=report,
            training=json.loads(training.read_text()),
        )
    ]
    verify_prior_rows(rows, native)
    report["outer_pearson"] += 0.01
    with pytest.raises(ValueError, match="differs"):
        verify_prior_rows(rows, native)


def test_compact_source_bytes_are_authenticated():
    import hashlib

    from rico.experiments.teacher_cohort_summary import verify_compact_sources

    raw = b'{"fixture":true}'
    rows = [{"key": f"r{i}", "arm": "full", "run_id": f"id{i}"} for i in range(45)]
    ref = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "historical_verified_aggregate": "01MANZ9E7VCAQ8EFJXP0JSFKKN",
    }
    proof = {
        row["key"]: {
            "run_id": row["run_id"],
            "report": dict(ref),
            "training": dict(ref),
        }
        for row in rows
    }
    verify_compact_sources(rows, proof, lambda _: raw)
    with pytest.raises(ValueError, match="bytes differ"):
        verify_compact_sources(rows, proof, lambda _: b'{"fixture":false}')
    proof["r0"]["run_id"] = "wrong"
    with pytest.raises(ValueError, match="run identity differs"):
        verify_compact_sources(rows, proof, lambda _: raw)
