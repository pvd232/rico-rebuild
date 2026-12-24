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
    "archive/direct_mil_filtered_ot_20261005.json",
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


@pytest.mark.parametrize(
    "filename",
    [
        "direct_mil.json",
        "archive/direct_mil_string112_20261007.json",
        "asymmetric_hopfield.json",
    ],
)
def test_current_model_pointers_resolve_local_records(
    filename: str,
) -> None:
    """Follow the paths a reader uses to inspect either adopted model."""
    model = json.loads((ROOT / "models" / filename).read_text())
    fields = [
        "configuration",
        "model_inputs",
        "methods",
        "measurement",
        "artifact_index",
        "native_candidate",
        "verification",
    ]
    assert model["independently_verified"] is True
    assert model["status"] == "FROZEN"
    if model.get("trial") != "G":
        fields.extend(["runtime", "input_comparison", "native_confirmation"])
    assert "checkpoint_replay" not in model
    for field in fields:
        assert (ROOT / model[field]).is_file(), (filename, field, model[field])


def test_string112_checkpoint_matches_independent_native_confirmation() -> None:
    """Bind the selected MIL checkpoint and scores to its exact native confirmation."""
    model = json.loads(
        (ROOT / "models/archive/direct_mil_string112_20261007.json").read_text()
    )
    native = yaml.safe_load((ROOT / model["native_confirmation"]).read_text())
    verification = json.loads((ROOT / model["verification"]).read_text())
    publication = json.loads(
        (ROOT / model["native_benchmark"]["publication"]).read_text()
    )
    candidate = (ROOT / model["native_candidate"]).read_bytes()
    assert native["status"] == verification["status"] == "verified"
    assert len(candidate) == native["run"]["bytes"]
    assert hashlib.sha256(candidate).hexdigest() == native["run"]["sha256"]
    assert verification["candidate"] == model["native_candidate"]
    assert verification["confirmation"] == model["native_confirmation"]
    assert all(
        artifact["passed"]
        and artifact["candidate_digest"] == artifact["confirmation_digest"]
        for artifact in native["artifacts"]
    )
    metric = next(m for m in native["metrics"] if m["metric_id"] == "pearson_delta")
    assert metric["matched"]
    assert metric["candidate_value"] == metric["confirmation_value"]
    assert metric["candidate_value"] == model["canonical_HOLD_PD"]
    assert (
        model["canonical_TUNE_PD"]
        == verification["training_comparison"]["tune"]["pearson_delta"]
    )
    assert publication["all_cloud_files_verified"]
    assert publication["run_graph_verified_after_promotion"]
    for field in ("selected_checkpoint", "tune_predictions", "hold_predictions"):
        selected = model[field]
        published = publication["files"][selected["path"]]
        assert selected["sha256"] == published["sha256"]
        assert selected["bytes"] == published["bytes"]
        assert selected["stored_at"] == published["stored_at"]
        assert selected["stored_at"]["kind"] == "gcs"
    assert model["selected_checkpoint"]["sha256"] == verification["checkpoint_sha256"]
    previous = json.loads((ROOT / model["previous_checkpoint"]).read_text())
    assert (
        previous["selected_checkpoint"]["sha256"]
        == verification["reference_checkpoint_sha256"]
    )
    assert (
        previous["selected_checkpoint"]["sha256"]
        != model["selected_checkpoint"]["sha256"]
    )
    assert previous["independently_verified"] is False
    assert verification["exact_training_reproduction"] is False


def test_current_hopfield_seeds_match_independent_native_confirmations() -> None:
    """Authenticate all three selected checkpoints and their confirmed HOLD scores."""
    model = json.loads((ROOT / "models/asymmetric_hopfield.json").read_text())
    verification = json.loads((ROOT / model["verification"]).read_text())
    assert verification["status"] == "verified"
    assert verification["independently_verified"] is True
    assert [s["canonical_seed"] for s in model["seeds"]] == [123457, 123458, 123459]
    for selected, measured in zip(model["seeds"], verification["seeds"], strict=True):
        native = yaml.safe_load((ROOT / selected["native_confirmation"]).read_text())
        candidate = (ROOT / selected["native_candidate"]).read_bytes()
        assert native["status"] == "verified"
        assert len(candidate) == native["run"]["bytes"]
        assert hashlib.sha256(candidate).hexdigest() == native["run"]["sha256"]
        assert all(
            a["passed"] and a["candidate_digest"] == a["confirmation_digest"]
            for a in native["artifacts"]
        )
        metric = next(m for m in native["metrics"] if m["metric_id"] == "pearson_delta")
        assert metric["matched"]
        assert metric["candidate_value"] == metric["confirmation_value"]
        assert metric["candidate_value"] == selected["canonical_HOLD_PD"]
        assert measured["exact_standalone_inference"] is True
        assert measured["direct_comparison"]["tune"]["exact"] is True
        assert measured["direct_comparison"]["hold"]["exact"] is True
        publication = json.loads(
            (ROOT / selected["native_benchmark"]["publication"]).read_text()
        )
        assert publication["all_cloud_files_verified"] is True
        assert publication["run_graph_verified_after_promotion"] is True
        for field in ("selected_checkpoint", "tune_predictions", "hold_predictions"):
            artifact = selected[field]
            raw = (ROOT / artifact["path"]).read_bytes()
            published = publication["files"][artifact["path"]]
            assert len(raw) == artifact["bytes"] == published["bytes"]
            assert hashlib.sha256(raw).hexdigest() == artifact["sha256"]
            assert artifact["sha256"] == published["sha256"]
            assert artifact["stored_at"] == published["stored_at"]
            assert artifact["stored_at"]["kind"] == "gcs"
    assert model["mean_HOLD_PD"] == verification["mean_HOLD"]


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
    [
        ("mil", "archive/direct_mil_string112_20261007.json"),
        ("hopfield", "asymmetric_hopfield.json"),
    ],
)
def test_frozen_all_treated_models_bind_saved_measurements(
    family: str, filename: str
) -> None:
    """Use the completed all-treated scores, checkpoints and TUNE-selected policies."""
    model = json.loads((ROOT / "models" / filename).read_text())
    index = json.loads(
        (
            ROOT
            / (
                "benchmarks/string112_20261007.json"
                if family == "mil"
                else "benchmarks/current.json"
            )
        ).read_text()
    )
    rows = json.loads((ROOT / model["measurement"]).read_text())
    artifacts = json.loads((ROOT / model["artifact_index"]).read_text())
    inputs = json.loads((ROOT / model["model_inputs"]).read_text())
    assert model["status"] == index["status"] == "FROZEN"
    assert model["control_correction"] == index["control_correction"] == "zero"
    assert model["ot_treated_cells"] == 253188
    assert model["ot_control_cells"] == inputs["control_cells"] == 10576
    assert model["control_prior_blocks"] == ["annotation", "ppi", "corum"]
    assert model["control_Joung_inputs"] is False
    assert inputs["schema"] == "rico.direct-model-inputs.v1"
    assert inputs["ot_treated_population"] == "all original FIT and TUNE cells"
    assert index["models"][family]["model_id"] == model["model_id"]
    for record in model.get("seeds", [model]):
        row = next(
            row
            for row in rows
            if row["model"] == family
            and row["seed"] == record["canonical_seed"]
            and row.get("trial") == model.get("trial")
        )
        assert row["TUNE"] == record["canonical_TUNE_PD"]
        assert row["HOLD"] == record["canonical_HOLD_PD"]
        checkpoint = record["selected_checkpoint"]
        expected = artifacts[checkpoint["path"]]
        assert checkpoint["sha256"] == expected["sha256"]
        assert checkpoint["bytes"] == expected["bytes"]
        assert checkpoint["remote_path"] == expected["path"]
        if family == "hopfield":
            policy = json.loads((ROOT / record["selection"]).read_text())["policy"]
            assert policy["epoch"] == record["selected_epoch"]
            assert policy["topk"] == record["top_k"]
            assert policy["regime"] == record["retrieval_policy"]
    if family == "hopfield":
        expected_mean = sum(row["HOLD"] for row in rows if row["model"] == family) / 3
        assert model["mean_HOLD_PD"] == expected_mean
        assert index["models"][family]["mean_HOLD_pearson_delta"] == expected_mean


def test_no_root_experiment_launchers() -> None:
    """Keep historical experiment code under archive or experiments."""
    tracked = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        .decode()
        .split("\0")
    )
    launchers = [
        name
        for name in tracked
        if name and "/" not in name and name.endswith((".py", ".sh"))
    ]
    assert not launchers, launchers
