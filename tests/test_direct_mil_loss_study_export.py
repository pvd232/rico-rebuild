"""Test descriptive report calculations against fixed fixtures and saved evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tools.direct_mil_loss_study_export import (
    export,
    figures,
    gradient_summary,
    observation_identity,
    paired_bootstrap,
)

BASELINE = (
    Path(__file__).resolve().parents[1] / "archive/reports/loss_study/123460_baseline"
)


def test_constant_paired_effect_has_constant_interval() -> None:
    """Resampling identical paired differences cannot introduce effect variance."""
    result = paired_bootstrap(np.full(273, 0.01))
    assert result["mean_difference"] == pytest.approx(0.01)
    assert result["interval_95_percentile"] == pytest.approx([0.01, 0.01])


def test_paired_bootstrap_repeats_with_fixed_seed() -> None:
    """The descriptive interval is reproducible without changing model RNG state."""
    values = np.linspace(-0.1, 0.1, 273)
    assert paired_bootstrap(values) == paired_bootstrap(values)


@pytest.mark.parametrize(
    "values", [np.array([float("nan"), 0.0]), np.zeros((2, 2)), np.array([1.0])]
)
def test_invalid_paired_axis_is_rejected(values: np.ndarray) -> None:
    """Invalid or nonfinite row-score differences cannot yield a reported interval."""
    with pytest.raises(ValueError):
        paired_bootstrap(values)


def test_saved_baseline_gradient_geometry_is_reproduced() -> None:
    """Recorded weighted norms and dot products recover the reviewed baseline ratio."""
    packet = json.loads((BASELINE / "traces/0.json").read_text())["fit"]
    summary = gradient_summary(packet)
    assert summary["teacher_response_norm_ratio"] == pytest.approx(11.949663041372967)
    assert summary["teacher_response_cosine"] == pytest.approx(0.3351320853292216)
    assert summary["scalar_parameter_count"] == 5118740


def test_export_preserves_unavailable_tune_terms(tmp_path: Path) -> None:
    """All scalar states export without replacing unavailable TUNE teacher/total by zero."""
    export([BASELINE], tmp_path)
    with (tmp_path / "scalar_curves.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 130
    with (tmp_path / "optimizer_updates.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 64
    tune = [row for row in rows if row["split"] == "tune"]
    assert all(row["total"] == "" and row["raw_teacher_identity"] == "" for row in tune)
    with (tmp_path / "parameter_gradients.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 2096


def test_projected_gene_term_name_uses_the_same_vector_accounting() -> None:
    """Renaming the active correlation coordinate must not change vector algebra."""
    packet = json.loads((BASELINE / "traces/0.json").read_text())["fit"]
    expected = gradient_summary(packet)["teacher_response_norm_ratio"]
    old, new = "coefficient_corr_loss", "projected_gene_corr_loss"
    norms = packet["global_weighted_gradient_norms"]
    norms[new] = norms.pop(old)
    packet["global_pairs"] = {
        key.replace(old, new): value for key, value in packet["global_pairs"].items()
    }
    for record in packet["parameters"].values():
        record["terms"][new] = record["terms"].pop(old)
    assert gradient_summary(packet)["teacher_response_norm_ratio"] == expected


def test_duplicate_run_is_not_double_counted(tmp_path: Path) -> None:
    """A repeated input cannot manufacture another completed fit in the report."""
    with pytest.raises(ValueError, match="Duplicate run"):
        export([BASELINE, BASELINE], tmp_path)
    assert not (tmp_path / "observations.json").exists()


def test_changed_hold_bytes_are_rejected(tmp_path: Path) -> None:
    """A valid selection receipt cannot authorize altered row-score evidence."""
    import shutil

    changed = Path(shutil.copytree(BASELINE, tmp_path / "changed"))
    (changed / "hold_row_scores.npz").write_bytes(b"changed observation")
    with pytest.raises(ValueError, match="HOLD bytes changed"):
        export([changed], tmp_path / "output")


def test_resumed_observation_keeps_its_original_execution() -> None:
    """Finalizing a resumed fit must not relabel earlier measurements as newly observed."""
    final = {
        "run_id": "recovery",
        "source_commit": "workflow-two",
        "variant": "projected_gene",
    }
    before = {"run_id": "original", "github_sha": "workflow-one"}
    after = {"run_id": "recovery", "github_sha": "workflow-two"}
    original = observation_identity(final, before)
    resumed = observation_identity(final, after)
    assert original["run_id"] == resumed["run_id"] == "recovery"
    assert original["observation_run_id"] == "original"
    assert original["observation_workflow_sha"] == "workflow-one"
    assert resumed["observation_run_id"] == "recovery"
    assert final == {
        "run_id": "recovery",
        "source_commit": "workflow-two",
        "variant": "projected_gene",
    }


def test_figures_include_total_and_term_level_gradient_diagnostics(
    tmp_path: Path,
) -> None:
    """A complete baseline renders scalar and gradient views as separate PDF/PNG figures."""
    figures([BASELINE], tmp_path)
    for suffix in ("weighted_terms", "weighted_gradient_norms", "term_PD_alignment"):
        for extension in ("png", "pdf"):
            path = tmp_path / f"123460_baseline_{suffix}.{extension}"
            assert path.exists() and path.stat().st_size > 1000
