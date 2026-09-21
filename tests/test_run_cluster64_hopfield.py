from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import yaml
from viper.execution.results import RunResult

from rico.commands.run_cluster64_hopfield import (
    EVALUATION_REPORT_PATH,
    _find_pearson_delta_report,
    _write_cluster64_benchmark_record,
)
from rico.experiments.cluster64_hopfield import CLUSTER64_VARIANTS

RUN_ROOT = (
    "experiments/k562_cluster64_hopfield_v5/runs/cluster64_canonical_sota_v5"
    "/01M2Z9TN42N22VJ9H39KZZRE1R"
)


def _result(root: Path, *, store_commit: str) -> SimpleNamespace:
    snapshot = SimpleNamespace(
        kind="local",
        workspace=root,
        store=".viper/store",
        commit=store_commit,
    )
    stage = SimpleNamespace(
        stage_id="evaluate_hopfield",
        snapshot=snapshot,
        resolved_spec=SimpleNamespace(
            path=f"{RUN_ROOT}/stages/evaluate_hopfield/resolved.yaml"
        ),
    )
    latest_attempt = SimpleNamespace(resolved_stages=(stage,))
    return SimpleNamespace(
        path=root / RUN_ROOT / "resolved.yaml",
        latest_attempt=latest_attempt,
        status="succeeded",
    )


def test_find_pearson_delta_report_uses_local_store_when_run_tree_lacks_report(
    tmp_path: Path,
) -> None:
    report = tmp_path / ".viper/store/revabc" / RUN_ROOT / EVALUATION_REPORT_PATH
    report.parent.mkdir(parents=True)
    report.write_text(
        json.dumps({"candidate": {"pearson_delta": 0.5711996429072174}}),
        encoding="utf-8",
    )

    result = cast(RunResult, _result(tmp_path, store_commit="revabc"))

    assert _find_pearson_delta_report(tmp_path, result) == report


def test_find_pearson_delta_report_prefers_run_tree_report(tmp_path: Path) -> None:
    result = cast(RunResult, _result(tmp_path, store_commit="revabc"))
    local_report = (
        result.path.parent
        / "artifacts/evaluate_hopfield/evaluation_report/hopfield/evaluation"
        / "pearson_delta.json"
    )
    local_report.parent.mkdir(parents=True)
    local_report.write_text(
        json.dumps({"candidate": {"pearson_delta": 0.5753614327934133}}),
        encoding="utf-8",
    )
    store_report = tmp_path / ".viper/store/revabc" / RUN_ROOT / EVALUATION_REPORT_PATH
    store_report.parent.mkdir(parents=True)
    store_report.write_text(
        json.dumps({"candidate": {"pearson_delta": 0.5711996429072174}}),
        encoding="utf-8",
    )

    assert _find_pearson_delta_report(tmp_path, result) == local_report


def test_cluster64_benchmark_record_writes_run_indexed_manifest(
    tmp_path: Path,
) -> None:
    result = cast(RunResult, _result(tmp_path, store_commit="revabc"))
    report_path = tmp_path / ".viper/store/revabc" / RUN_ROOT / EVALUATION_REPORT_PATH
    report_path.parent.mkdir(parents=True)
    report = {
        "candidate": {"pearson_delta": 0.5711996429072174},
        "scoring_surface": "global_control_log1p_cp10k_pearson_delta",
        "scoring_function": "src/rico/eval/metrics.py::pearson_delta",
    }

    benchmark_path = _write_cluster64_benchmark_record(
        tmp_path,
        variant_id="cluster64_canonical_sota_v5",
        variant_spec=CLUSTER64_VARIANTS["cluster64_canonical_sota_v5"],
        result=result,
        report_source=str(report_path),
        report=report,
    )

    assert benchmark_path == (
        tmp_path
        / "benchmarks/cluster64_hopfield/runs/k562_cluster64_hopfield_v5"
        / "cluster64_canonical_sota_v5/01M2Z9TN42N22VJ9H39KZZRE1R"
        / "benchmark.yaml"
    )
    manifest = yaml.safe_load(benchmark_path.read_text(encoding="utf-8"))
    assert manifest["selected_model"] == {
        "stage_id": "train_hopfield",
        "artifact_name": "model",
    }
    assert manifest["metric"]["value"] == 0.5711996429072174
    assert manifest["source_score_report"] == str(report_path)
    assert (
        tmp_path
        / "benchmarks/cluster64_hopfield/runs/k562_cluster64_hopfield_v5"
        / "cluster64_canonical_sota_v5/01M2Z9TN42N22VJ9H39KZZRE1R"
        / "pearson_delta.json"
    ).is_file()


def test_reported_sota_lockdown_variant_matches_stated_parameters() -> None:
    spec = CLUSTER64_VARIANTS["cluster64_reported_sota_lockdown"]

    assert spec.infer.topk == 960
    assert spec.infer.adaptive_tau_min == 0.050
    assert spec.infer.adaptive_tau_max == 0.400
    assert spec.infer.adaptive_theta == 0.70
    assert spec.infer.dual_space_base_weight == 0.25
    assert spec.infer.dual_space_ood_weight == 0.40
    assert spec.infer.prior_ridge_lambda == 50.0
    assert spec.infer.residual_ridge_lambda == 25000.0
    assert spec.infer.residual_weight == 0.15
    assert spec.infer.snr_alpha == 0.25
    assert spec.infer.snr_power == 0.40
