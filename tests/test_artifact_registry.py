from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from rico.artifacts.registry import (
    CanonicalArtifact,
    artifact_by_name,
    artifact_status,
    materialize_artifact,
)


def _artifact(name: str, path: str, raw: bytes) -> CanonicalArtifact:
    return CanonicalArtifact(
        name=name,
        path=Path(path),
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        data_role="training",
        producer_experiment="experiment",
        producer_variant="variant",
        producer_run_id="run",
        producer_stage="stage",
        producer_artifact=name,
        provenance_source=Path("metadata.json"),
        remote_uri="gs://bucket/object",
    )


def test_registry_names_control_state_by_semantic_role() -> None:
    artifact = artifact_by_name("control_state")

    assert artifact.path == Path("inputs/control_state/control_state.npz")
    assert (
        artifact.producer_experiment == "k562_response_reconstruction_from_control_bank"
    )
    assert artifact.producer_run_id == "01M2VMC3EJJR13BQ5588WJY86C"
    assert artifact.producer_stage == "build_control_state_projection"
    assert artifact.producer_artifact == "control_state"
    assert (
        artifact.sha256
        == "628257953c3d2b61948d2e7ccf5603b03da0f48d1536521e5f57dc20d9ca2dca"
    )


def test_registry_names_response_coordinate_inputs_by_semantic_role() -> None:
    artifacts = {
        artifact_by_name(name).name: artifact_by_name(name)
        for name in (
            "matched_control_residuals",
            "matched_control_residual_cells",
            "matched_control_residuals_metadata",
            "response_program_bank",
            "response_program_bank_metadata",
            "response_coordinates",
            "response_coordinates_metadata",
        )
    }

    assert all(
        artifact.producer_experiment == "k562_response_reconstruction_from_control_bank"
        for artifact in artifacts.values()
    )
    assert all(
        artifact.producer_run_id == "01M2VMC3EJJR13BQ5588WJY86C"
        for artifact in artifacts.values()
    )
    assert artifacts["matched_control_residuals"].producer_stage == (
        "build_matched_control_residuals"
    )
    assert artifacts["response_program_bank"].producer_stage == (
        "build_response_program_bank"
    )
    assert artifacts["response_coordinates"].producer_stage == (
        "build_response_coordinates"
    )
    assert artifacts["matched_control_residual_cells"].sha256 == (
        "649650f335b0fb107293281794c4fb3fcfd4a6e4f0599fe8d63d9fd9ea0a84de"
    )
    assert all(
        artifact.remote_uri.startswith(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
        )
        for artifact in artifacts.values()
    )


def test_registry_covers_rotation_free_response_target_dependencies() -> None:
    bundle_metadata = json.loads(
        Path(
            "experiments/rotation_free_response_targets/response_target_bundle.json"
        ).read_text(encoding="utf-8")
    )
    declared = {
        artifact["name"]: artifact
        for artifact in (
            bundle_metadata["base_metadata"]["source_artifacts"]
            + bundle_metadata["source_artifacts"]
        )
    }

    for name, declared_artifact in declared.items():
        registered = artifact_by_name(name)
        assert registered.sha256 == declared_artifact["sha256"]
        assert registered.bytes == declared_artifact["bytes"]
        assert registered.remote_uri.startswith(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/"
        )


def test_status_finds_verified_candidate_in_artifact_bundle(tmp_path: Path) -> None:
    raw = b"canonical bytes"
    artifact = _artifact("example", "inputs/example.bin", raw)
    object_path = tmp_path / "artifacts" / "bundle" / "objects" / "aa" / "object-id"
    object_path.parent.mkdir(parents=True)
    object_path.write_bytes(raw)
    manifest = tmp_path / "artifacts" / "bundle" / "manifest.json"
    manifest.write_text(
        (
            '{"entries":[{"sha256":"'
            + artifact.sha256
            + '","path":"objects/aa/object-id"}]}'
        ),
        encoding="utf-8",
    )

    locations = artifact_status(tmp_path, artifact)

    assert len(locations) == 1
    assert locations[0].source == "viper_artifact_bundle"
    assert locations[0].verified


def test_materialize_rejects_missing_verified_candidate(tmp_path: Path) -> None:
    artifact = _artifact("example", "inputs/example.bin", b"expected")
    wrong = tmp_path / "wrong.bin"
    wrong.write_bytes(b"wrong")

    with pytest.raises(FileNotFoundError, match="example is not available locally"):
        materialize_artifact(tmp_path, artifact, extra_paths=(wrong,))


def test_materialize_copies_verified_candidate_to_canonical_path(
    tmp_path: Path,
) -> None:
    raw = b"expected"
    artifact = _artifact("example", "inputs/example.bin", raw)
    source = tmp_path / "source.bin"
    source.write_bytes(raw)

    target = materialize_artifact(tmp_path, artifact, extra_paths=(source,))

    assert target == tmp_path / "inputs/example.bin"
    assert target.read_bytes() == raw
