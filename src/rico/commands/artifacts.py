"""Inspect and restore canonical RICO input artifacts.

This command gives named access to repository-critical inputs that are otherwise
only visible through nested VIPER provenance records.

Example:
    python -m rico.commands.artifacts --root . status control_state
    python -m rico.commands.artifacts --root . materialize control_state --from /path/to/control_state.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rico.artifacts import (
    ArtifactLocation,
    artifact_by_name,
    artifact_status,
    canonical_artifacts,
    materialize_artifact,
)


def _location_line(location: ArtifactLocation) -> str:
    status = "verified" if location.verified else "mismatch"
    return (
        f"  - {status} {location.source} {location.path} "
        f"sha256={location.sha256} bytes={location.bytes}"
    )


def _print_artifact_status(root: Path, name: str, extra_paths: tuple[Path, ...]) -> int:
    artifact = artifact_by_name(name)
    locations = artifact_status(root, artifact, extra_paths=extra_paths)
    print(f"{artifact.name}")
    print(f"  canonical_path: {artifact.path}")
    print(
        "  producer_run: "
        f"{artifact.producer_experiment}/runs/"
        f"{artifact.producer_variant}/{artifact.producer_run_id}"
    )
    print(f"  producer_stage: {artifact.producer_stage}")
    print(f"  producer_artifact: {artifact.producer_artifact}")
    print(f"  expected_sha256: {artifact.sha256}")
    print(f"  expected_bytes: {artifact.bytes}")
    print(f"  remote_uri: {artifact.remote_uri}")
    if not locations:
        print("  local_status: missing")
        print(f"  provenance_source: {artifact.provenance_source}")
        return 1
    print("  local_status: found")
    for location in locations:
        print(_location_line(location))
    return 0 if any(location.verified for location in locations) else 1


def _list_artifacts() -> int:
    for artifact in canonical_artifacts():
        print(
            f"{artifact.name}\t{artifact.path}\t"
            f"{artifact.producer_stage}/{artifact.producer_artifact}\t"
            f"{artifact.sha256}\t{artifact.bytes}"
        )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    subcommands = parser.add_subparsers(dest="command", required=True)

    subcommands.add_parser("list")

    status = subcommands.add_parser("status")
    status.add_argument("names", nargs="*")
    status.add_argument(
        "--from", dest="extra_paths", type=Path, action="append", default=[]
    )

    materialize = subcommands.add_parser("materialize")
    materialize.add_argument("name")
    materialize.add_argument(
        "--from", dest="extra_paths", type=Path, action="append", default=[]
    )
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    root = arguments.root.resolve()
    if arguments.command == "list":
        raise SystemExit(_list_artifacts())
    if arguments.command == "status":
        names = arguments.names or [artifact.name for artifact in canonical_artifacts()]
        codes = [
            _print_artifact_status(root, name, tuple(arguments.extra_paths))
            for name in names
        ]
        raise SystemExit(0 if all(code == 0 for code in codes) else 1)
    if arguments.command == "materialize":
        artifact = artifact_by_name(arguments.name)
        path = materialize_artifact(
            root,
            artifact,
            extra_paths=tuple(arguments.extra_paths),
        )
        print(path)
        raise SystemExit(0)


if __name__ == "__main__":
    main()
