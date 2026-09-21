"""Find and materialize canonical RICO input artifacts by semantic name."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class CanonicalArtifact:
    """One named input file required by a canonical RICO workflow."""

    name: str
    path: Path
    sha256: str
    bytes: int
    data_role: str
    producer_experiment: str
    producer_variant: str
    producer_run_id: str
    producer_stage: str
    producer_artifact: str
    provenance_source: Path
    remote_uri: str


@dataclass(frozen=True)
class ArtifactLocation:
    """One verified or rejected on-disk location for a canonical artifact."""

    path: Path
    source: str
    sha256: str
    bytes: int
    verified: bool


CONTROL_STATE_SOURCE = Path("inputs/regenerated/response_target_bundle.json")

_CANONICAL_ARTIFACTS: tuple[CanonicalArtifact, ...] = (
    CanonicalArtifact(
        name="control_state",
        path=Path("inputs/control_state/control_state.npz"),
        sha256="628257953c3d2b61948d2e7ccf5603b03da0f48d1536521e5f57dc20d9ca2dca",
        bytes=15_841_336,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_control_state_projection",
        producer_artifact="control_state",
        provenance_source=CONTROL_STATE_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "9857d0118f73b970a77b093bcabb2b9f840030eebcb63eeeec0f2f5676c9c319/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_control_state_projection/control_state/control_state/control_state.npz"
        ),
    ),
    CanonicalArtifact(
        name="control_state_metadata",
        path=Path("inputs/control_state/control_state.json"),
        sha256="539b98078353c40324529e41e81b0b078176e0ea8f971087a2313ee9c2634284",
        bytes=1_900,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_control_state_projection",
        producer_artifact="control_state_metadata",
        provenance_source=CONTROL_STATE_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "9857d0118f73b970a77b093bcabb2b9f840030eebcb63eeeec0f2f5676c9c319/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_control_state_projection/control_state_metadata/control_state/"
            "control_state.json"
        ),
    ),
    CanonicalArtifact(
        name="perturbation_splits",
        path=Path("inputs/splits/perturbation_splits.json"),
        sha256="3428e2a5b29bc9a7299cd1334e6acb260dbfb95a09bd79b6ea34d233c250949c",
        bytes=27_192,
        data_role="training",
        producer_experiment="k562_perturbation_split_source",
        producer_variant="canonical",
        producer_run_id="01M2TYYAW133YRDEYQQCAR21PS",
        producer_stage="download_perturbation_splits",
        producer_artifact="perturbation_splits",
        provenance_source=CONTROL_STATE_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "7aae9b16623833f6b15bc87315cad6e6289b2a0cfaf28fe06625679a400f6d26/"
            "experiments/k562_perturbation_split_source/runs/canonical/"
            "01M2TYYAW133YRDEYQQCAR21PS/artifacts/download_perturbation_splits/"
            "perturbation_splits/splits/perturbation_splits.json"
        ),
    ),
)


def canonical_artifacts() -> tuple[CanonicalArtifact, ...]:
    """Return every semantic input artifact registered for local restoration."""

    return _CANONICAL_ARTIFACTS


def artifact_by_name(name: str) -> CanonicalArtifact:
    """Return one registered artifact by semantic name."""

    by_name = {artifact.name: artifact for artifact in _CANONICAL_ARTIFACTS}
    try:
        return by_name[name]
    except KeyError as error:
        choices = ", ".join(sorted(by_name))
        raise KeyError(
            f"unknown canonical artifact {name!r}; choose one of: {choices}"
        ) from error


def _file_identity(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size


def _location(path: Path, source: str, artifact: CanonicalArtifact) -> ArtifactLocation:
    sha256, bytes_count = _file_identity(path)
    return ArtifactLocation(
        path=path,
        source=source,
        sha256=sha256,
        bytes=bytes_count,
        verified=sha256 == artifact.sha256 and bytes_count == artifact.bytes,
    )


def _manifest_candidates(root: Path, artifact: CanonicalArtifact) -> Iterable[Path]:
    for manifest in sorted((root / "artifacts").glob("*/manifest.json")):
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for entry in payload.get("entries", []):
            if not isinstance(entry, dict):
                continue
            if entry.get("sha256") != artifact.sha256:
                continue
            path = entry.get("path")
            if isinstance(path, str):
                yield manifest.parent / path


def _cache_candidate(root: Path, artifact: CanonicalArtifact) -> Path:
    return (
        root
        / ".viper"
        / "cache"
        / "verified-objects"
        / artifact.sha256[:2]
        / artifact.sha256
    )


def artifact_status(
    root: Path,
    artifact: CanonicalArtifact,
    *,
    extra_paths: Iterable[Path] = (),
) -> tuple[ArtifactLocation, ...]:
    """Return every local candidate for one semantic artifact."""

    candidates: list[tuple[Path, str]] = [
        (root / artifact.path, "canonical_path"),
        (_cache_candidate(root, artifact), "viper_verified_object_cache"),
    ]
    candidates.extend((path, "explicit_path") for path in extra_paths)
    candidates.extend(
        (path, "viper_artifact_bundle") for path in _manifest_candidates(root, artifact)
    )

    locations: list[ArtifactLocation] = []
    seen: set[Path] = set()
    for path, source in candidates:
        resolved = path.resolve()
        if resolved in seen or not path.exists() or not path.is_file():
            continue
        seen.add(resolved)
        locations.append(_location(path, source, artifact))
    return tuple(locations)


def materialize_artifact(
    root: Path,
    artifact: CanonicalArtifact,
    *,
    extra_paths: Iterable[Path] = (),
) -> Path:
    """Copy one verified candidate to the artifact's canonical local path."""

    locations = artifact_status(root, artifact, extra_paths=extra_paths)
    verified = [location for location in locations if location.verified]
    if not verified:
        raise FileNotFoundError(
            f"{artifact.name} is not available locally; expected sha256="
            f"{artifact.sha256} bytes={artifact.bytes} path={artifact.path}"
        )

    target = root / artifact.path
    source = verified[0].path
    if target.exists():
        current = _location(target, "canonical_path", artifact)
        if current.verified:
            return target
        raise FileExistsError(f"canonical artifact path has different bytes: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target
