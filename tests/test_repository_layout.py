"""Observe local model links and the Viper repository storage boundary."""

import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIRMED_MODELS = (
    "direct_mil.json",
    "archive/direct_mil_distribution_control_20261005.json",
    "archive/asymmetric_hopfield_distribution_control_20261005.json",
)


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
    fields = [
        "configuration",
        "model_inputs",
        "native_candidate",
        "publication",
        "methods",
        "historical_pointer",
        "measurement",
    ]
    if model["independently_verified"]:
        fields.extend(
            (
                "native_confirmation",
                "cloud_publication",
                "cloud_verification",
                "cloud_benchmark_reference",
                "checkpoint_replay",
            )
        )
    else:
        assert model["status"] == "FROZEN"
        assert "native_confirmation" not in model
        assert "checkpoint_replay" not in model
    for field in fields:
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


@pytest.mark.parametrize("filename", CONFIRMED_MODELS)
def test_native_benchmark_authenticates_relocated_run(filename: str) -> None:
    """Match each restored run's bytes to its independent benchmark record."""
    model = json.loads((ROOT / "models" / filename).read_text())
    benchmark_path = model["native_confirmation"]
    benchmark = yaml.safe_load((ROOT / benchmark_path).read_text())
    run = benchmark["run"]
    data = (ROOT / run["stored_at"]["path"]).read_bytes()
    assert len(data) == run["bytes"]
    assert hashlib.sha256(data).hexdigest() == run["sha256"]


@pytest.mark.parametrize("filename", CONFIRMED_MODELS)
def test_current_cloud_records_bind_confirmed_checkpoints(filename: str) -> None:
    """Authenticate saved benchmarks, replayed checkpoints and their recorded source revision."""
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
        snapshot = subprocess.check_output(
            ["git", "archive", request["source_commit"], *request["source_files"]],
            cwd=ROOT,
        )
        with tarfile.open(fileobj=io.BytesIO(snapshot)) as archive:
            for path, digest in request["source_files"].items():
                source = archive.extractfile(path)
                assert source is not None
                assert hashlib.sha256(source.read()).hexdigest() == digest
    assert model["split"]["fit"] == 1703
    assert model["main_Joung_inputs"] is False


@pytest.mark.parametrize(
    "family,filename",
    [("mil", "direct_mil.json"), ("hopfield", "asymmetric_hopfield.json")],
)
def test_frozen_zero_models_bind_saved_measurements(family: str, filename: str) -> None:
    """Bind the final choice to completed runs and keep confirmation claims separate."""
    model = json.loads((ROOT / "models" / filename).read_text())
    summary = json.loads((ROOT / model["control_comparison"]).read_text())
    index = json.loads((ROOT / "benchmarks/current.json").read_text())
    assert model["status"] == index["status"] == "FROZEN"
    assert model["control_correction"] == index["control_correction"] == "zero"
    assert summary["retained_correction"] == "zero"
    assert model["control_prior_blocks"] == ["annotation", "ppi", "corum"]
    assert model["control_Joung_inputs"] is False
    assert index["models"][family]["model_id"] == model["model_id"]
    sources = json.loads(
        (
            ROOT
            / f"experiments/control_correction_comparison_20261005/{family}_zero.sources.json"
        ).read_text()
    )
    assert sources["control_components"]["artifact"]["artifact_name"] == "zero"
    for record in model.get("seeds", [model]):
        row = next(
            r
            for r in summary["runs"]
            if r["model"] == family
            and r["arm"] == "zero"
            and r["seed"] == record["canonical_seed"]
        )
        assert row["TUNE_pearson_delta"] == record["canonical_TUNE_PD"]
        assert row["HOLD_pearson_delta"] == record["canonical_HOLD_PD"]
        assert row["candidate"] == record["native_candidate"]
        run_path = ROOT / record["native_candidate"]
        run = yaml.safe_load(run_path.read_text())
        assert run["status"] == "succeeded"
        attempt_path = (
            run_path.parent / f"attempts/{run['successful_attempt_id']}/resolved.yaml"
        )
        attempt = yaml.safe_load(attempt_path.read_text())
        assert attempt["status"] == "succeeded"
        publication = json.loads((ROOT / record["publication"]).read_text())
        assert publication["independently_verified"] == record["independently_verified"]
        measurements = [
            json.loads(line)
            for line in (ROOT / record["measurement"]).read_text().splitlines()
        ]
        assert measurements[-1]["value"] == pytest.approx(
            record["canonical_HOLD_PD"], abs=1e-7
        )
        if family == "hopfield":
            checkpoint = record["selected_checkpoint"]
            stage = next(
                s
                for s in attempt["resolved_stages"]
                if s["stage_id"] == "train_hopfield"
            )
            assert checkpoint["stage"] == stage
            spec = yaml.safe_load((ROOT / record["configuration"]).read_text())
            assert checkpoint["path"] == spec["outputs"]["model"]["path"]
            assert checkpoint["artifact_name"] == "model"
            policy = json.loads((ROOT / record["selection"]).read_text())["policy"]
            assert policy["epoch"] == record["selected_epoch"]
            assert policy["topk"] == record["top_k"]
            assert policy["regime"] == record["retrieval_policy"]
            assert (ROOT / record["model_inputs"]).is_file()
    if family == "hopfield":
        assert model["mean_HOLD_PD"] == summary["HOLD_means"]["hopfield/zero"]
        assert (
            index["models"][family]["mean_HOLD_pearson_delta"] == model["mean_HOLD_PD"]
        )
