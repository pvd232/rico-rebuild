"""CPU-only HOLD diagnostics of TUNE-selected checkpoints; never selection inputs."""

import argparse
import fcntl
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
from viper._cloud import GcsRepository, ViperCloudDestination
from viper.cloud import ViperCloud
from viper.references import GcsStageResultSnapshotRef, ResolvedFileRef
from viper.serialization import parse_yaml_bytes

REL = Path("archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup")


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def capture(root, report, receipt):
    arm = json.loads(receipt.read_text())
    out = receipt.parent / "hold_diagnostic.json"
    if out.exists():
        return
    run = (root / arm["candidate"]).parent
    terminal = parse_yaml_bytes((run / "resolved.yaml").read_bytes())
    attempt = parse_yaml_bytes(
        (
            run / "attempts" / str(terminal["successful_attempt_id"]) / "resolved.yaml"
        ).read_bytes()
    )
    stage = next(
        s for s in attempt["resolved_stages"] if s["stage_id"] == "evaluate_response"
    )
    snapshot = GcsStageResultSnapshotRef(**stage["snapshot"])
    source = ViperCloud.for_snapshot(root, snapshot)
    files = [
        f
        for f in source.list_files(snapshot)
        if "/artifacts/evaluate_response/predictions/" in f.path
        and f.path.endswith(".npz")
    ]
    if len(files) != 1:
        raise ValueError("Ambiguous HOLD prediction artifact")
    f = files[0]
    ref = ResolvedFileRef(
        sha256=f.sha256, bytes=f.bytes, stored_at=source.file_ref(snapshot, f.path)
    )
    # Separate name avoids racing the final confirmation reporter.
    path = receipt.parent / "hold_diagnostic_predictions.npz"
    source.fetch_to_path(ref, path)
    with np.load(path, allow_pickle=False) as z:
        x = np.asarray(z["prediction"], np.float64)
        y = np.asarray(z["target"], np.float64)
        x = x - x.mean(1, keepdims=True)
        y = y - y.mean(1, keepdims=True)
        rows = (x * y).sum(1) / np.maximum(
            np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1e-8
        )
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite HOLD metrics")
    record = dict(
        arm=arm["label"],
        tune_pd=arm["tune"],
        hold_pd=float(rows.mean()),
        selected_epoch=arm["selected_epoch"],
        completed_passes=arm["completed_passes"],
        termination=arm["termination"],
        source=arm["source"],
        selection_split="tune",
        diagnostic_split="hold",
        used_for_selection=False,
        checkpoint="best TUNE",
        n=len(rows),
        prediction_ref=ref.model_dump(mode="json"),
        captured_at=time.time(),
    )
    # Cloud-verify the diagnostic before publishing its local completed receipt.
    staging = out.with_name("hold_diagnostic_pending.json")
    write(staging, record)
    cloud = ViperCloud(
        root, GcsRepository(bucket="mantra-mlfg-prod-uscentral1-8e7a", prefix="viper")
    )
    refs = cloud.resolved_files(
        ViperCloudDestination(owner="pvd232", workspace="rico_rebuild"),
        {str(out.relative_to(root)): staging},
    )
    for cloud_ref in refs.values():
        cloud.verify_file(cloud_ref)
    write(
        receipt.parent / "hold_diagnostic_cloud_ref.json",
        {k: v.model_dump(mode="json") for k, v in refs.items()},
    )
    os.replace(staging, out)
    print(json.dumps(record), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--architecture-root", type=Path, required=True)
    p.add_argument("--family-root", type=Path, required=True)
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    lock = (a.family_root / REL / "hold_diagnostics.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    studies = [
        (a.architecture_root, "rico_clean_suite_20261003"),
        (a.family_root, "rico_family_study_20261003"),
    ]
    while True:
        for root, name in studies:
            report = root / REL / name
            for receipt in sorted(report.glob("*/result.json")):
                try:
                    capture(root, report, receipt)
                except Exception:
                    print(
                        "DIAGNOSTIC_RETRY "
                        + str(receipt)
                        + "\n"
                        + traceback.format_exc(),
                        flush=True,
                    )
        if a.once:
            return
        done = (
            a.family_root / REL / "rico_family_study_20261003" / "pipeline_status.json"
        )
        if (
            done.exists()
            and json.loads(done.read_text()).get("status")
            == "family_verified_and_published"
        ):
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
