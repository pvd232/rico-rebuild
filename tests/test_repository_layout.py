"""Observe local model links and the Viper repository storage boundary."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_retired_root_directories_have_no_aliases() -> None:
    """Require one local home for historical files and presentation exports."""
    for name in (
        "artifacts",
        "evidence",
        "provenance",
        "references",
        "reports",
        "output",
    ):
        assert not (ROOT / name).exists(), name
        assert not (ROOT / name).is_symlink(), name


@pytest.mark.parametrize("filename", ["direct_mil.json", "asymmetric_hopfield.json"])
def test_current_model_pointers_resolve_local_records(
    filename: str,
) -> None:
    """Follow the paths a reader uses to inspect either adopted model."""
    model = json.loads((ROOT / "models" / filename).read_text())
    for field in (
        "configuration",
        "model_inputs",
        "native_candidate",
        "native_confirmation",
        "cloud_publication",
        "cloud_verification",
        "cloud_benchmark_reference",
        "publication",
        "methods",
        "historical_pointer",
        "checkpoint_replay",
    ):
        assert (ROOT / model[field]).is_file(), (filename, field, model[field])


def test_historical_mil_checkpoint_keeps_its_producing_run_identity() -> None:
    """A local directory migration must preserve the published checkpoint."""
    model = json.loads((ROOT / "models/archive/direct_mil_20261004.json").read_text())
    checkpoint = model["selected_checkpoint"]
    assert (
        checkpoint["sha256"]
        == "59471521d1aa1be24708c8acd6579cc6d18f3b5414693e2d9c2511d0e9d99859"
    )
    assert checkpoint["stored_at"]["path"].startswith("experiments/")
    assert model["native_candidate"].startswith("experiments/")


@pytest.mark.parametrize("filename", ["direct_mil.json", "asymmetric_hopfield.json"])
def test_native_benchmark_authenticates_relocated_run(filename: str) -> None:
    """Match each restored run's bytes to its independent benchmark record."""
    model = json.loads((ROOT / "models" / filename).read_text())
    benchmark_path = model["native_confirmation"]
    benchmark = yaml.safe_load((ROOT / benchmark_path).read_text())
    run = benchmark["run"]
    data = (ROOT / run["stored_at"]["path"]).read_bytes()
    assert len(data) == run["bytes"]
    assert hashlib.sha256(data).hexdigest() == run["sha256"]


@pytest.mark.parametrize("filename", ["direct_mil.json", "asymmetric_hopfield.json"])
def test_current_cloud_records_bind_confirmed_checkpoints(filename: str) -> None:
    """Authenticate benchmarks, replayed checkpoints and current numerical source."""
    model = json.loads((ROOT / "models" / filename).read_text())
    records = model.get("seeds", [model])
    for record in records:
        native = yaml.safe_load((ROOT / record["native_confirmation"]).read_text())
        cloud_path = ROOT / record["cloud_verification"]
        raw = cloud_path.read_bytes()
        cloud = yaml.safe_load(raw)
        reference = json.loads(
            (cloud_path.parent / "cloud_benchmark.ref.json").read_text()
        )
        assert len(raw) == reference["bytes"]
        assert hashlib.sha256(raw).hexdigest() == reference["sha256"]
        assert reference["stored_at"]["kind"] == "gcs"
        assert cloud["status"] == native["status"] == "verified"
        for result in (native, cloud):
            assert all(artifact["passed"] for artifact in result["artifacts"])
            metric = next(
                m for m in result["metrics"] if m["metric_id"] == "pearson_delta"
            )
            assert metric["matched"]
            assert metric["candidate_value"] == record["canonical_HOLD_PD"]
        checkpoint = json.loads(
            (cloud_path.parent / "cloud_checkpoint.ref.json").read_text()
        )
        assert checkpoint == record["selected_checkpoint"]
        assert checkpoint["stored_at"]["kind"] == "gcs"
        replay_path = ROOT / record["checkpoint_replay"]
        replay = json.loads(replay_path.read_text())
        assert checkpoint["sha256"] == replay["checkpoint_sha256"]
        assert replay["training_vs_tune_replay"]["exact"]
        assert replay["evaluation_vs_hold_replay"]["exact"]
        request = json.loads((replay_path.parent / "request.json").read_text())
        for path, digest in request["source_files"].items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    assert model["split"]["fit"] == 1703
    assert model["main_Joung_inputs"] is False
