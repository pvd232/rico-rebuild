"""Verify the curated GRN build command."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from viper.references import LocalFileRef, ResolvedRunRef

from rico.commands.grn import execute_grn_build, source_artifact, summarize_result


def _reference(tmp_path: Path, name: str = "grn") -> ResolvedRunRef:
    """Return one resolved run reference for command tests."""
    return ResolvedRunRef(
        sha256="a" * 64,
        bytes=11,
        stored_at=LocalFileRef(
            workspace=tmp_path,
            store_id="b" * 32,
            commit="c" * 64,
            path=f"experiments/{name}/runs/canonical/run/resolved.yaml",
        ),
    )


def test_source_artifact_binds_declared_stage_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bind an upstream source run without exposing file-system shortcuts."""
    resolved = _reference(tmp_path, "prior_source_example")

    def fake_resolve(root: Path, source: object) -> ResolvedRunRef:
        assert root == tmp_path
        assert source == tmp_path / "runs/example/resolved.yaml"
        return resolved

    monkeypatch.setattr("rico.commands.grn.resolve_run_reference", fake_resolve)

    artifact = source_artifact(
        tmp_path,
        "runs/example/resolved.yaml",
        stage_id="download_example_records",
        path="inputs/sources/example.tsv",
    )

    assert artifact.run == resolved
    assert artifact.artifact.stage_id == "download_example_records"
    assert artifact.artifact.artifact_name == "source"
    assert artifact.path == "inputs/sources/example.tsv"


def test_execute_grn_build_runs_declared_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the retained GRN plan as the command's only build path."""
    calls: dict[str, object] = {}

    def fake_environment(root: Path) -> tuple[object, object]:
        calls["environment_root"] = root
        return object(), object()

    def fake_source_artifact(
        root: Path,
        run: object,
        *,
        stage_id: str,
        artifact_name: str = "source",
        path: str,
    ) -> object:
        return {
            "root": root,
            "run": run,
            "stage_id": stage_id,
            "artifact_name": artifact_name,
            "path": path,
        }

    def fake_declare(**kwargs: object) -> object:
        calls["declare_kwargs"] = kwargs
        return SimpleNamespace(experiment_id="k562_fusion_donor_faithful_mixed_grn")

    def fake_plan(*args: object, **kwargs: object) -> object:
        calls["plan_args"] = args
        calls["plan_kwargs"] = kwargs
        return ("plan", args, kwargs)

    def fake_run(selected_plan: object, *, repository_root: Path) -> object:
        calls["selected_plan"] = selected_plan
        calls["repository_root"] = repository_root
        return SimpleNamespace(
            status="succeeded",
            path=tmp_path
            / "experiments/k562_fusion_donor_faithful_mixed_grn/runs/canonical/run/resolved.yaml",
            reference=_reference(tmp_path),
        )

    monkeypatch.setattr("rico.commands.grn.build_environment", fake_environment)
    monkeypatch.setattr("rico.commands.grn.source_artifact", fake_source_artifact)
    monkeypatch.setattr("rico.commands.grn.declare_grn_build_experiment", fake_declare)
    monkeypatch.setattr("rico.commands.grn.plan", fake_plan)
    monkeypatch.setattr("rico.commands.grn.execution.run", fake_run)

    result = execute_grn_build(
        tmp_path,
        dorothea_run="dorothea",
        collectri_run="collectri",
    )

    assert result.status == "succeeded"
    assert calls["environment_root"] == tmp_path
    assert calls["repository_root"] == tmp_path
    declare_kwargs = cast(dict[str, Any], calls["declare_kwargs"])
    assert declare_kwargs["dorothea"] == {
        "root": tmp_path,
        "run": "dorothea",
        "stage_id": "download_dorothea_omnipath_signed_interactions",
        "artifact_name": "source",
        "path": "inputs/sources/dorothea_human_signed.tsv",
    }
    assert declare_kwargs["collectri"] == {
        "root": tmp_path,
        "run": "collectri",
        "stage_id": "download_collectri_interaction_evidence",
        "artifact_name": "source",
        "path": "inputs/sources/collectri_human_interaction_evidence.json",
    }


def test_execute_grn_build_rejects_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop before printing a reference when VIPER reports a failed GRN run."""

    monkeypatch.setattr(
        "rico.commands.grn.build_environment",
        lambda root: (object(), object()),
    )
    monkeypatch.setattr("rico.commands.grn.source_artifact", lambda *a, **k: object())
    monkeypatch.setattr(
        "rico.commands.grn.declare_grn_build_experiment",
        lambda **kwargs: SimpleNamespace(
            experiment_id="k562_fusion_donor_faithful_mixed_grn"
        ),
    )
    monkeypatch.setattr("rico.commands.grn.plan", lambda *a, **k: object())
    monkeypatch.setattr(
        "rico.commands.grn.execution.run",
        lambda selected_plan, *, repository_root: SimpleNamespace(status="failed"),
    )

    with pytest.raises(RuntimeError, match="curated GRN build failed: failed"):
        execute_grn_build(tmp_path, dorothea_run="dorothea", collectri_run="collectri")


def test_summarize_result_returns_repo_relative_grn_run_path(tmp_path: Path) -> None:
    """Print the GRN run path a user can pass to family64."""
    result = SimpleNamespace(
        status="succeeded",
        path=tmp_path
        / "experiments/k562_fusion_donor_faithful_mixed_grn/runs/canonical/run/resolved.yaml",
        reference=_reference(tmp_path),
    )

    payload = summarize_result(tmp_path, cast(Any, result))

    assert payload["status"] == "succeeded"
    assert (
        payload["resolved_run"]
        == "experiments/k562_fusion_donor_faithful_mixed_grn/runs/canonical/run/resolved.yaml"
    )
    assert payload["reference"]["sha256"] == "a" * 64
