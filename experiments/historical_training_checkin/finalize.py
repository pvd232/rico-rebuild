"""Bind every reconciled historical training identity to local catalog evidence."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tarfile
from pathlib import Path
from zipfile import ZipFile, is_zipfile

from viper.runs import ExternalRun

ROOT = Path.cwd()
BASE = ROOT / "experiments/historical_training_checkin"
BATCH = "01MAJS4YE555K1C2GXRVFTG9BV"


def main():
    manifest = json.loads((BASE / "reconciliation.json").read_text())
    with sqlite3.connect(f"file:{ROOT}/.viper/catalog.sqlite3?mode=ro", uri=True) as conn:
        artifacts = {}
        for (raw,) in conn.execute("SELECT payload_json FROM artifacts"):
            item = json.loads(raw)
            artifacts[item["run_id"], item["artifact_name"]] = item
        runs = {x["run_id"]: x for (raw,) in conn.execute("SELECT payload_json FROM runs")
                if (x := json.loads(raw))}
    assert runs[BATCH]["status"] == "succeeded" and runs[BATCH]["verification"] == "verified"

    cache = ROOT / ".viper/store/objects"
    checked = set()

    def local_file(artifact, expected_sha256=None):
        files = artifact["files"]
        choices = [x["file"] for x in files
                   if expected_sha256 is None or x["file"]["sha256"] == expected_sha256]
        if len(choices) != 1:
            raise ValueError("ambiguous artifact member")
        file = choices[0]
        digest = file["sha256"]
        path = cache / digest[:2] / digest
        if digest not in checked:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError("local catalog payload identity changed")
            if path.stat().st_size != file["bytes"]:
                raise ValueError("local catalog payload size changed")
            checked.add(digest)
        return file, path

    def evidence_ref(artifact, file):
        run = runs[artifact["run_id"]]
        if run["status"] != "succeeded" or run["verification"] != "verified":
            raise ValueError("catalog import/check-in itself is unverified")
        return {
            "run_id": artifact["run_id"],
            "artifact": artifact["artifact_name"],
            "citation": artifact["citation"],
            "artifact_path": file["path"],
            "artifact_sha256": file["sha256"],
        }

    batch_artifact = artifacts[BATCH, "evidence"]
    batch_file, batch_path = local_file(batch_artifact)
    archive_members = {}
    receipts = []
    batch_count = 0
    with ZipFile(batch_path) as batch_zip:
        for row in manifest["records"]:
            sha = row["sha256"]
            exact = []
            if "output_name" in row:
                key = row["output_name"]
                art = artifacts[BATCH, key]
                file, path = local_file(art)
                original = ExternalRun.model_validate_json(path.read_bytes())
                expected = ExternalRun.model_validate(manifest["checkins"][key])
                if original != expected:
                    raise ValueError("record output differs from source manifest")
                member = next(x for x in original.evidence if x.path.endswith("/training.json"))
                if member.sha256 != sha or hashlib.sha256(batch_zip.read(member.path)).hexdigest() != sha:
                    raise ValueError("training evidence does not match original identity")
                exact.append(evidence_ref(art, file) | {
                    "original_id": original.original_id,
                    "evidence": evidence_ref(batch_artifact, batch_file),
                    "archive_member": member.path,
                    "original_status": original.status,
                })
                batch_count += 1
            elif row["checkin_run_id"]:
                art = artifacts[row["checkin_run_id"], "record"]
                file, path = local_file(art)
                record = ExternalRun.model_validate_json(path.read_bytes())
                member = next(x for x in record.evidence if x.sha256 == sha)
                exact.append(evidence_ref(art, file) | {
                    "original_id": record.original_id,
                    "archive_member": member.path,
                    "original_status": record.status,
                })
            else:
                for match in row["catalog_members"]:
                    art = artifacts[match["run_id"], match["artifact"]]
                    file, path = local_file(art, match["archive_sha256"])
                    key = file["sha256"], match["archive_member"]
                    if key not in archive_members:
                        if is_zipfile(path):
                            with ZipFile(path) as archive:
                                raw = archive.read(key[1])
                        else:
                            with tarfile.open(path) as archive, archive.extractfile(key[1]) as stream:
                                raw = stream.read()
                        archive_members[key] = hashlib.sha256(raw).hexdigest()
                    if archive_members[key] != sha:
                        raise ValueError("catalog archive member identity changed")
                    exact.append(evidence_ref(art, file) | {"archive_member": key[1]})
            if not exact:
                raise ValueError("unreconciled inventory identity")
            receipts.append({
                "training_sha256": sha,
                "disposition": row["disposition"],
                "references": exact,
            })
    if len(receipts) != 199 or batch_count != 115:
        raise ValueError("historical receipt coverage differs from manifest")
    report = {
        "schema_version": 1,
        "scope": "All 199 inventoried exact training.json byte identities",
        "batch_run": BATCH,
        "new_record_artifacts": batch_count,
        "reconciled": len(receipts),
        "receipts": receipts,
        "verification_note": "Catalog check-ins, artifact bytes and matching original training-file identities checked; historical training execution or reported metrics are not thereby independently certified.",
    }
    (BASE / "receipts.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("verified receipts:", len(receipts), "new outputs:", batch_count,
          "local artifact payloads:", len(checked))


if __name__ == "__main__":
    main()
