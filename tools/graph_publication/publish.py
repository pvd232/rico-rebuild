"""Publish the selected models using VIPER's checked copy operation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi
from viper._cloud import HuggingFaceRepository
from viper.execution import promote_run_to_cloud
from viper.execution._promotion_worker import CopyRequest
from viper.execution._publication import write_synchronized
from viper.serialization import document_digest

from rico.domain.mil.serialization import file_sha256


def publish(
    request_path: Path, output: Path, pilot: int | None = None
) -> dict[str, Any]:
    """Copy the graph and retain the worker's verified result."""
    request = CopyRequest.model_validate_json(request_path.read_bytes())
    if pilot is not None:
        selected = request.inventory.roots[pilot]
        inventory = request.inventory.model_copy(
            update={"roots": (selected,), "supporting_roots": (), "required_files": {}}
        )
        request = request.model_copy(update={"inventory": inventory})
    api = HfApi()
    for host in request.policy.hosts:
        if isinstance(host, HuggingFaceRepository):
            info = api.repo_info(host.repository, repo_type=host.repo_type)
            if not info.private:
                raise ValueError("The model destination must be private")
            api.auth_check(host.repository, repo_type=host.repo_type, write=True)
    settings = request.repository_root / "viper.toml"
    settings_hash = file_sha256(settings)
    runs = promote_run_to_cloud(
        request.repository_root,
        request.inventory.roots,
        request.destination,
        policy=request.policy,
        limits=request.limits,
        required_files=request.inventory.required_files,
        supporting_roots=request.inventory.supporting_roots,
        trusted_source_repositories=request.trusted_source_repositories,
    )
    result_path = (
        request.repository_root
        / ".viper/promotion"
        / document_digest(request)
        / "result.json"
    )
    result: dict[str, Any] = json.loads(result_path.read_bytes())
    actual = [run.model_dump(mode="json") for run in runs]
    recorded = [
        run for host in result["publications"] for run in host["destination_roots"]
    ]
    if actual != recorded or any(not host["passed"] for host in result["publications"]):
        raise ValueError("The copy result differs from the returned model references")
    if file_sha256(settings) != settings_hash:
        raise ValueError("The source storage settings changed")
    write_synchronized(
        output, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    )
    return result


def main() -> None:
    """Read the frozen request and optionally select one model for the pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", type=int)
    args = parser.parse_args()
    result = publish(args.request, args.output, args.pilot)
    print(
        json.dumps(
            {"operation_sha256": result["operation_sha256"], "output": str(args.output)}
        )
    )


if __name__ == "__main__":
    main()
