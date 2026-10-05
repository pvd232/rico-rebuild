"""Verify the catalog-backed primitive source acquisition command."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from viper.references import GitSource, LocalFileRef, ResolvedRunRef

from rico.commands.prior_source import execute_prior_source, summarize_result

SOURCE = GitSource.model_validate(
    {"repository": "https://github.com/pvd232/rico-rebuild.git", "commit": "d" * 40}
)


def _reference(tmp_path: Path) -> ResolvedRunRef:
    """Return one resolved run reference for command-output assertions."""
    return ResolvedRunRef(
        sha256="a" * 64,
        bytes=11,
        stored_at=LocalFileRef(
            workspace=tmp_path,
            store_id="b" * 32,
            commit="c" * 64,
            path="experiments/prior_source_example/runs/canonical/run/resolved.yaml",
        ),
    )


def test_execute_prior_source_runs_catalog_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the reviewed catalog declaration as the only acquisition source."""
    calls: dict[str, object] = {}
    root = tmp_path
    catalog = Path("configs/priors/source_catalog.json")

    def fake_environment(selected_root: Path) -> tuple[GitSource, object]:
        calls["environment_root"] = selected_root
        return SOURCE, object()

    def fake_declare(catalog_path: Path, source_id: str) -> object:
        calls["catalog_path"] = catalog_path
        calls["source_id"] = source_id
        return SimpleNamespace(experiment_id="prior_source_example")

    def fake_plan(*args: object, **kwargs: object) -> object:
        calls["plan_args"] = args
        calls["plan_kwargs"] = kwargs
        return ("plan", args, kwargs)

    def fake_run(selected_plan: object, *, repository_root: Path) -> object:
        calls["selected_plan"] = selected_plan
        calls["repository_root"] = repository_root
        return SimpleNamespace(
            status="succeeded",
            path=root
            / "experiments/prior_source_example/runs/canonical/run/resolved.yaml",
            reference=_reference(root),
        )

    monkeypatch.setattr(
        "rico.commands.prior_source.build_environment", fake_environment
    )
    monkeypatch.setattr(
        "rico.commands.prior_source.declare_catalog_source_experiment",
        fake_declare,
    )
    monkeypatch.setattr("rico.commands.prior_source.plan", fake_plan)
    monkeypatch.setattr("rico.commands.prior_source.execution.run", fake_run)

    result = execute_prior_source(root, "example_source", catalog=catalog)

    assert result.status == "succeeded"
    assert calls["environment_root"] == root
    assert calls["catalog_path"] == root / catalog
    assert calls["source_id"] == "example_source"
    assert calls["repository_root"] == root


def test_execute_prior_source_rejects_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop before printing a reference when VIPER reports a failed run."""

    def fake_environment(selected_root: Path) -> tuple[GitSource, object]:
        return SOURCE, object()

    def fake_declare(catalog_path: Path, source_id: str) -> object:
        return SimpleNamespace(experiment_id="prior_source_example")

    def fake_plan(*args: object, **kwargs: object) -> object:
        return ("plan", args, kwargs)

    def fake_run(selected_plan: object, *, repository_root: Path) -> object:
        return SimpleNamespace(status="failed")

    monkeypatch.setattr(
        "rico.commands.prior_source.build_environment", fake_environment
    )
    monkeypatch.setattr(
        "rico.commands.prior_source.declare_catalog_source_experiment",
        fake_declare,
    )
    monkeypatch.setattr("rico.commands.prior_source.plan", fake_plan)
    monkeypatch.setattr("rico.commands.prior_source.execution.run", fake_run)

    with pytest.raises(RuntimeError, match="prior source acquisition failed: failed"):
        execute_prior_source(tmp_path, "example_source")


def test_summarize_result_returns_repo_relative_run_path(tmp_path: Path) -> None:
    """Print the path a user can pass to later VIPER commands."""
    result = SimpleNamespace(
        status="succeeded",
        path=tmp_path
        / "experiments/prior_source_example/runs/canonical/run/resolved.yaml",
        reference=_reference(tmp_path),
    )

    payload = summarize_result(tmp_path, cast(Any, result))

    assert payload["status"] == "succeeded"
    assert (
        payload["resolved_run"]
        == "experiments/prior_source_example/runs/canonical/run/resolved.yaml"
    )
    assert payload["reference"]["sha256"] == "a" * 64
