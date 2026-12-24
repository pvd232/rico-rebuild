"""Retain compact, previously verified TxPert receipts without target arrays."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.runs import ExternalRun
from viper.stages import StageContext, build
from viper.storage import workflow

from rico.experiments.txpert_checkin import PROJECTION_SHA, verify_scores

FILES = {
    "scores": "scores.json",
    "execution": "execution.json",
    "metrics": "metrics.json",
    "record": "record.json",
    "resolved": "resolved.yaml",
    "result": "result.json",
    "checksums": "SHA256SUMS",
}


@build(config=BuildConfig)
def retain(context: StageContext[BuildConfig]) -> None:
    """Verify local compact bytes and bind the prior independent remote check."""
    raw = {name: context.input_file(name).read_bytes() for name in FILES}
    projection = context.input_file("projection").read_bytes()
    if hashlib.sha256(projection).hexdigest() != PROJECTION_SHA:
        raise ValueError("Projection source differs")
    checksums = {
        name: digest
        for digest, name in (
            line.split() for line in raw["checksums"].decode().splitlines()
        )
    }
    for name, filename in FILES.items():
        if (
            name != "checksums"
            and hashlib.sha256(raw[name]).hexdigest() != checksums[filename]
        ):
            raise ValueError("Compact receipt checksum differs")
    report = json.loads(raw["scores"])
    values = verify_scores(report, json.loads(projection))
    old = ExternalRun.model_validate_json(raw["record"])
    if values != old.reported_metrics or values != json.loads(raw["metrics"]):
        raise ValueError("Remote and local derived metrics differ")
    original_evidence = {x.path: x.sha256 for x in old.evidence}
    if (
        original_evidence.get("delta_profiles.npz") != report["delta_profiles_sha256"]
        or original_evidence.get("projection.json") != PROJECTION_SHA
        or original_evidence.get("scores.json") != checksums["scores.json"]
        or original_evidence.get("execution.json") != checksums["execution.json"]
    ):
        raise ValueError("Native remote evidence references differ")
    result = json.loads(raw["result"])
    if result["error"] is not None:
        raise ValueError("Remote native execution did not succeed")
    run_id = result["invocation"]["context"]["run_id"]
    if run_id not in raw["resolved"].decode() or old.status != "succeeded":
        raise ValueError("Remote native run identity differs")
    record = ExternalRun.model_validate(
        {
            "original_id": f"txpert/verified-remote/{run_id}",
            "status": "succeeded",
            "seed": 1,
            "config": {
                "remote_native_run": run_id,
                "external_execution": old.original_id,
                "verification_scope": "Compact receipt bytes and reported per-perturbation membership/mean reverified locally; raw group-mean Pearson independently verified on remote worker before teardown, not reproduced locally.",
                "remote_group_profile_sha256": report["delta_profiles_sha256"],
            },
            "reported_metrics": values,
            "evidence": [
                {
                    "path": FILES[name],
                    "sha256": hashlib.sha256(value).hexdigest(),
                    "bytes": len(value),
                }
                for name, value in raw.items()
            ],
        }
    )
    record.verify_files(
        {filename: context.input_file(name) for name, filename in FILES.items()}
    )
    context.outputs["record"].write_text(record.model_dump_json(indent=2) + "\n")
    context.outputs["metrics"].write_bytes(raw["metrics"])
    context.outputs["scores"].write_bytes(raw["scores"])


def run(root: Path, location: Path, projection: Path) -> Path:
    declaration = stage(
        retain,
        stage_id="retain_txpert_" + location.name,
        inputs={
            **{
                name: input(
                    name, path=(location / filename).as_posix(), data_role=DataRole.TEST
                )
                for name, filename in FILES.items()
            },
            "projection": input(
                "projection", path=projection.as_posix(), data_role=DataRole.TRAIN
            ),
        },
        outputs={
            name: output(relative_path=f"{name}.json", data_role=DataRole.TEST)
            for name in ("record", "metrics", "scores")
        },
        file_access="declared",
        reuse="verified",
    )
    with workflow(root, destination="local"):
        result = execution.run(
            plan(stage=declaration, output="scores", framework="numpy"), root=root
        )
        if (
            result.status != "succeeded"
            or api.verify_run(run=result.path).status != "ok"
        ):
            raise RuntimeError("Compact receipt verification failed")
        return result.path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--location", required=True, type=Path)
    parser.add_argument("--projection", required=True, type=Path)
    args = parser.parse_args()
    print(run(Path.cwd(), args.location, args.projection), flush=True)


if __name__ == "__main__":
    main()
