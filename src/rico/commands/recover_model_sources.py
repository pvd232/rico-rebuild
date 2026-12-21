"""Recover RICO's historical source files as new, verified VIPER downloads.

The old runs predate VIPER's cloud manifests. Follow the recorded SHA-256
chain from the repository's run references through the successful attempt
and producer stage to the selected file. The new download starts at that
archived file. It does not claim to rerun the original scientific computation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import HttpUrl
from viper import execution
from viper.authoring import StageDraft, download, plan
from viper.http import EnvSecretRef, HttpOrigin, HttpRequestSpec, HttpRetrievalPolicy
from viper.outputs import OutputDraft, output
from viper.roles import DataRole
from viper.serialization import parse_yaml_bytes
from viper.storage import workflow

from rico.artifacts import artifact_by_name
from rico.plans.model_inputs import write_references

BUCKET = "mantra-mlfg-prod-uscentral1-8e7a"
ORIGIN = HttpOrigin(scheme="https", host="storage.googleapis.com", port=443)
CREDENTIAL = EnvSecretRef(
    variable="RICO_DATA_TOKEN",
    header="authorization",
    prefix="Bearer ",
    authorized_origins=frozenset({ORIGIN}),
)
ROLES = {
    "training": DataRole.TRAIN,
    "validation": DataRole.TUNE,
    "benchmark": DataRole.BENCHMARK,
}
BENCHMARK = {"benchmark_split", "benchmark_truth"}
ATLAS = {"raw_atlas", "slim_atlas", "control_state"}
Record = dict[str, Any]


def object_url(snapshot: Record, path: str) -> str:
    """Locate a file in one of the two RICO workspaces in the original bucket.

    The earliest atlas receipts call this store viper_cloud and omit its
    bucket and prefix. Both spellings refer to the same archived objects.
    """
    if (
        snapshot["kind"] not in {"gcs", "viper_cloud"}
        or snapshot.get("bucket", BUCKET) != BUCKET
        or snapshot.get("prefix", "viper") != "viper"
        or (snapshot["owner"], snapshot["workspace"])
        not in {("machina", "rico"), ("pvd232", "rico_rebuild")}
    ):
        raise ValueError("Unrecognized RICO archive location")
    parts = [snapshot[key] for key in ("owner", "workspace", "revision")]
    if any("/" in part for part in parts) or any(
        part in {"", ".", ".."} for part in [*parts, *path.split("/")]
    ):
        raise ValueError("Invalid archive path")
    key = "/".join([*parts, path])
    return f"https://{ORIGIN.host}/{BUCKET}/viper/{quote(key)}"


def receipt(
    fetch: Callable[[str], bytes], ref: Record, snapshot: Record | None = None
) -> Record:
    """Authenticate each record before using it to locate the next one."""
    address = ref["stored_at"] if snapshot is None else snapshot
    path = address["path"] if snapshot is None else ref["path"]
    body = fetch(object_url(address, path))
    if len(body) != ref["bytes"] or hashlib.sha256(body).hexdigest() != ref["sha256"]:
        raise ValueError(f"Receipt length or SHA-256 differs for {path}")
    doc = parse_yaml_bytes(body)
    if not isinstance(doc, dict) or doc.get("schema_version") != 2:
        raise ValueError(f"Unexpected RICO receipt schema for {path}")
    return doc


def select_file(
    pin: Record, fetch: Callable[[str], bytes]
) -> tuple[HttpRequestSpec, OutputDraft]:
    """Select exactly one successful producer and retain its original use restriction.

    Several stages emit the same output name. The stage ID and artifact name
    together select the bytes. The caller's alias only names the new output.
    """
    run = receipt(fetch, pin["run"])
    attempt_id = run["successful_attempt_id"]
    if run["status"] != "succeeded" or not 1 <= attempt_id <= len(run["attempts"]):
        raise ValueError("Run has no successful attempt")
    attempt_ref = run["attempts"][attempt_id - 1]
    attempt = receipt(fetch, attempt_ref)
    if attempt["status"] != "succeeded" or attempt["attempt_id"] != attempt_id:
        raise ValueError("Successful attempt identity differs")
    stage_id = pin["artifact"]["stage_id"]
    name = pin["artifact"]["artifact_name"]
    (stage,) = (s for s in attempt["resolved_stages"] if s["stage_id"] == stage_id)
    producer = receipt(fetch, stage["resolved_spec"], stage["snapshot"])
    declared = producer["spec"]["outputs"][name]
    saved = producer["artifacts"][name]
    if (
        declared["kind"] != "file"
        or saved["kind"] != "file"
        or declared["path"] != saved["file"]["path"]
        or declared["relative_path"] != saved["relative_path"]
        or declared["data_role"] != pin["data_role"]
    ):
        raise ValueError(f"Output path or role differs for {stage_id}.{name}")
    file = saved["file"]
    # Preserve the chain in the frozen request. A reader can reproduce the
    # selection from the checked-in reference even after the local cache expires.
    version = "/".join(
        (
            pin["run"]["sha256"],
            attempt_ref["sha256"],
            stage["resolved_spec"]["sha256"],
            stage_id,
            name,
        )
    )
    request = HttpRequestSpec(
        url=HttpUrl(object_url(stage["snapshot"], file["path"])),
        version=version,
        expected_body_bytes=file["bytes"],
        expected_body_sha256=file["sha256"],
        credentials=CREDENTIAL,
    )
    return request, output(
        relative_path=saved["relative_path"], data_role=ROLES[declared["data_role"]]
    )


# Only recover measurements that the current reconstruction does not build.
# The new foundation supplies the raw atlas, catalog and UniProt requests.
ARCHIVED_INPUTS = {
    "control-programs": ("response_source_artifacts.json", {"raw_atlas"}),
    "interactions": (
        "interaction_source_artifacts.json",
        {"catalog", "request_manifest"},
    ),
    "regulation": ("mil_regulation_source_artifacts.json", set()),
}


def source_pins(root: Path, group: str) -> dict[str, Record]:
    """Keep HOLD truth separate. Only rebuilding it requires the two atlases."""
    if group in ARCHIVED_INPUTS:
        filename, replaced = ARCHIVED_INPUTS[group]
        saved = json.loads((root / "configs/inputs" / filename).read_bytes())
        selected = {name: ref for name, ref in saved.items() if name not in replaced}
        if not selected or any(
            ref["data_role"] != "training" for ref in selected.values()
        ):
            raise ValueError(f"Expected training inputs for {group}")
        return selected
    if group == "annotations":
        # This manifest pins the catalog, HGNC, accession assignments,
        # coverage index and 33 original UniProt TSVs alongside control data.
        refs = json.loads((root / "configs/inputs/control_no_joung.json").read_bytes())
        return {
            name.removeprefix("annotation/"): pin
            for name, pin in refs.items()
            if name.startswith("annotation/")
        }
    model = "mil" if group in {"mil", "benchmark"} else "hopfield"
    path = root / f"configs/inputs/control_comparison_{model}.json"
    pins: dict[str, Record] = json.loads(path.read_bytes())
    if {n for n, p in pins.items() if p["data_role"] == "benchmark"} != (
        BENCHMARK if model == "mil" else set()
    ):
        raise ValueError("Unexpected benchmark membership")
    # The historical receipt identifies its original stage and output.
    # Only the local input name changes when we recover that output.
    if "ppi112" in pins:
        pins["interaction_features"] = pins.pop("ppi112")
    excluded = {
        "mil": BENCHMARK,
        "hopfield": ATLAS,
        "hopfield-atlas": set(),
        "benchmark": set(pins) - BENCHMARK,
    }[group]
    return {n: p for n, p in pins.items() if n not in excluded}


def control_bank_file(name: str) -> tuple[HttpRequestSpec, OutputDraft]:
    """Pin the original fitted programs and metadata by their file digests.

    The bank finished before the later control-state projection failed.
    The registry identifies the completed files independently of that run's
    terminal status. VIPER checks each file's size and SHA-256 on download.
    """
    bank = artifact_by_name(name)
    request = HttpRequestSpec(
        url=HttpUrl(
            bank.remote_uri.replace("gs://", "https://storage.googleapis.com/", 1)
        ),
        version=f"{bank.producer_run_id}/{bank.producer_stage}/{name}/{bank.sha256}",
        expected_body_bytes=bank.bytes,
        expected_body_sha256=bank.sha256,
        credentials=CREDENTIAL,
    )
    return request, output(
        relative_path=f"programs/{bank.path.name}", data_role=DataRole.TRAIN
    )


def recovery_stage(
    pins: dict[str, Record],
    fetch: Callable[[str], bytes],
    *,
    stage_id: str = "recover_rico_sources",
) -> StageDraft:
    """Pin the archived bytes and allow longer transfers for the 10 GB raw atlas."""
    selected = {n: select_file(p, fetch) for n, p in pins.items()}
    return download_files(stage_id, selected)


def download_files(
    stage_id: str, selected: dict[str, tuple[HttpRequestSpec, OutputDraft]]
) -> StageDraft:
    """Allow downloads up to the size of the largest pinned file."""

    return download(
        stage_id=stage_id,
        inputs={n: request for n, (request, _) in selected.items()},
        outputs={n: value for n, (_, value) in selected.items()},
        policy=HttpRetrievalPolicy(
            allowed_schemes=frozenset({"https"}),
            allowed_hosts=frozenset({ORIGIN.host}),
            allowed_ports=frozenset({443}),
            max_redirects=0,
            max_body_bytes=max(
                r.expected_body_bytes or 0 for r, _ in selected.values()
            ),
            timeout_seconds=3600,
            inactivity_timeout_seconds=60,
        ),
    )


def archived_downloads(root: Path, groups: tuple[str, ...]) -> dict[str, StageDraft]:
    """Verify the historical producers before planning any large transfers."""
    token = os.environ.get(CREDENTIAL.variable)
    if not token:
        raise ValueError(
            f"Set {CREDENTIAL.variable} to read the archived RICO source files"
        )
    with httpx.Client(
        headers={"Authorization": f"Bearer {token}"}, timeout=60
    ) as client:
        receipts = CachedReceipts(client)
        return {
            group: download_files(
                "recover_control_programs",
                {
                    name: control_bank_file(name)
                    for name in (
                        "control_program_bank",
                        "control_program_bank_metadata",
                    )
                },
            )
            if group == "control-programs"
            else recovery_stage(
                source_pins(root, group),
                receipts,
                stage_id="recover_" + group.replace("-", "_")
                if group in ARCHIVED_INPUTS
                else "recover_rico_sources",
            )
            for group in groups
        }


def execute(root: Path, group: str) -> Path:
    """Return new artifact pointers only after VIPER verifies every file."""
    stage = archived_downloads(root, (group,))[group]
    with workflow(root):
        result = execution.run(
            plan(stage=stage, output=next(iter(stage.outputs)), framework="numpy"),
            root=root,
        )
    if result.status != "succeeded":
        raise RuntimeError(f"Source recovery failed at {result.path}")
    destination = result.path.parent / "source_inputs.json"
    write_references(
        destination, {name: result.outputs[name].pointer for name in stage.outputs}
    )
    return destination


class CachedReceipts:
    """Fetch a shared run or attempt once per invocation. Always recheck its digest."""

    def __init__(self, client: httpx.Client) -> None:
        self.client = client
        self.records: dict[str, bytes] = {}

    def __call__(self, url: str) -> bytes:
        if url not in self.records:
            self.records[url] = self.client.get(url).raise_for_status().content
        return self.records[url]


def main() -> None:
    """Use a short-lived Google access token supplied through RICO_DATA_TOKEN."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group",
        choices=(
            "hopfield",
            "mil",
            "benchmark",
            "hopfield-atlas",
            "annotations",
            *ARCHIVED_INPUTS,
        ),
    )
    print(execute(Path.cwd(), parser.parse_args().group))


if __name__ == "__main__":
    main()
