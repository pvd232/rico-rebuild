"""Semantic artifact lookup for canonical RICO inputs."""

from __future__ import annotations

from rico.artifacts.registry import (
    ArtifactLocation,
    CanonicalArtifact,
    artifact_by_name,
    artifact_status,
    canonical_artifacts,
    materialize_artifact,
)

__all__ = [
    "ArtifactLocation",
    "CanonicalArtifact",
    "artifact_by_name",
    "artifact_status",
    "canonical_artifacts",
    "materialize_artifact",
]
