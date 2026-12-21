"""Verify the historical selection chain without contacting the archive."""

import hashlib
import json
from pathlib import Path

import httpx
import pytest
from viper.roles import DataRole

from rico.commands.recover_model_sources import (
    BUCKET,
    CachedReceipts,
    Record,
    archived_downloads,
    control_bank_file,
    object_url,
    recovery_stage,
    select_file,
    source_pins,
)

ROOT = Path(__file__).resolve().parents[1]
STORE = {
    "kind": "gcs",
    "bucket": BUCKET,
    "prefix": "viper",
    "owner": "machina",
    "workspace": "rico",
    "revision": "a" * 64,
}


def record(files: dict[str, bytes], path: str, fields: Record) -> Record:
    data = json.dumps({"schema_version": 2, **fields}).encode()
    files[object_url(STORE, path)] = data
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "stored_at": {**STORE, "path": path},
    }


def fixture() -> tuple[dict[str, bytes], Record]:
    files: dict[str, bytes] = {}
    spec = {
        "kind": "file",
        "path": "responses/x.pt",
        "relative_path": "x.pt",
        "data_role": "validation",
    }
    saved = {
        "kind": "file",
        "relative_path": "x.pt",
        "file": {"path": spec["path"], "bytes": 11, "sha256": "e" * 64},
    }
    stage = record(
        files,
        "producer",
        {"spec": {"outputs": {"matrix": spec}}, "artifacts": {"matrix": saved}},
    )
    stage["path"] = stage.pop("stored_at")["path"]
    attempt = record(
        files,
        "attempt",
        {
            "attempt_id": 1,
            "status": "succeeded",
            "resolved_stages": [
                {"stage_id": "fit", "snapshot": STORE, "resolved_spec": stage}
            ],
        },
    )
    run = record(
        files,
        "run",
        {"attempts": [attempt], "status": "succeeded", "successful_attempt_id": 1},
    )
    return files, {
        "run": run,
        "artifact": {"stage_id": "fit", "artifact_name": "matrix"},
        "data_role": "validation",
    }


def test_request_retains_producer_hash_and_role():
    files, pin = fixture()
    request, output = select_file(pin, files.__getitem__)
    assert str(request.url) == object_url(STORE, "responses/x.pt")
    assert request.expected_body_sha256 == "e" * 64
    assert request.expected_body_bytes == 11
    assert request.version.startswith(pin["run"]["sha256"])
    assert request.version.endswith("/fit/matrix")
    assert output.data_role == DataRole.TUNE


@pytest.mark.parametrize("path", ["run", "attempt", "producer"])
def test_reject_equal_length_mutation_before_parsing(path: str) -> None:
    files, pin = fixture()
    url = object_url(STORE, path)
    files[url] = b"!" + files[url][1:]
    with pytest.raises(ValueError, match="SHA-256"):
        select_file(pin, files.__getitem__)


def test_reject_relabelled_or_missing_output():
    files, pin = fixture()
    pin["data_role"] = "training"
    with pytest.raises(ValueError, match="role"):
        select_file(pin, files.__getitem__)
    pin["artifact"]["stage_id"] = "another"
    with pytest.raises(ValueError):
        select_file(pin, files.__getitem__)


def test_shared_model_sources_and_benchmark_are_disjoint():
    shared = source_pins(ROOT, "hopfield")
    mil = source_pins(ROOT, "mil")
    assert len(shared) == 6 and len(mil) == 15
    for name, ref in shared.items():
        assert all(mil[name][k] == ref[k] for k in ("run", "artifact", "data_role"))
    truth = source_pins(ROOT, "benchmark")
    assert set(truth) == {"benchmark_split", "benchmark_truth"}
    assert not set(mil).intersection(truth)
    assert set(source_pins(ROOT, "hopfield-atlas")) - set(shared) == {
        "control_state",
        "raw_atlas",
        "slim_atlas",
    }


def test_legacy_atlas_store_and_workspace_restriction():
    early = {k: v for k, v in STORE.items() if k not in {"bucket", "prefix"}}
    early["kind"] = "viper_cloud"
    assert object_url(early, "raw.h5ad") == object_url(STORE, "raw.h5ad")
    with pytest.raises(ValueError):
        object_url({**STORE, "bucket": "another"}, "raw.h5ad")
    with pytest.raises(ValueError):
        object_url(STORE, "../raw.h5ad")


def test_cached_records_rechecked_for_each_input():
    files, pin = fixture()
    requests: list[str] = []
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: fake_response(request, files, requests)
        )
    ) as client:
        fetch = CachedReceipts(client)
        stage = recovery_stage({"a": pin, "b": pin}, fetch)
        assert len(requests) == 3
        assert set(stage.outputs) == {"a", "b"}
        pin["run"]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="SHA-256"):
            select_file(pin, fetch)


def fake_response(
    request: httpx.Request, files: dict[str, bytes], requests: list[str]
) -> httpx.Response:
    requests.append(str(request.url))
    return httpx.Response(200, content=files[str(request.url)])


def test_original_control_and_network_inputs_exclude_rebuilt_files() -> None:
    assert set(source_pins(ROOT, "control-programs")) == {
        "control_program_bank",
        "control_program_bank_metadata",
    }
    interactions = source_pins(ROOT, "interactions")
    assert (
        "corum" in interactions
        and "catalog" not in interactions
        and "request_manifest" not in interactions
    )
    assert set(source_pins(ROOT, "regulation")) == {"dorothea", "collectri"}


def test_control_programs_use_completed_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """The downstream projection failure belongs to neither bank file."""
    monkeypatch.setenv("RICO_DATA_TOKEN", "fixture")
    stage = archived_downloads(ROOT, ("control-programs",))["control-programs"]
    expected = {
        "control_program_bank": "4432d031f609bfa6a5a6aa2d23194da26d1bbd83d3c7dc5106143a70469c2104",
        "control_program_bank_metadata": "b856eee81ec91e767ddc88be41edb10aa84f4b05cb12f04f622e9f154c12833b",
    }
    assert set(stage.outputs) == set(expected)
    for name, digest in expected.items():
        request, result = control_bank_file(name)
        assert request.expected_body_sha256 == digest
        assert result.data_role == DataRole.TRAIN
