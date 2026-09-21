from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from viper.execution.results import RunResult

from rico.commands.run_cluster64_hopfield import (
    EVALUATION_REPORT_PATH,
    _find_pearson_delta_report,
)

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
