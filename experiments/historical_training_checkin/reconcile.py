"""Reconcile training-log identities against Git, catalog archives, and P7 receipts."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import subprocess
import tarfile
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, is_zipfile

from viper.references import GitSource, SnapshotFileRef
from viper.runs import ExternalRun

ROOT = Path.cwd()
ACTIVITY = Path.home() / "Library/Application Support/RICO"
DEST = ROOT / "experiments/historical_training_checkin"
EVIDENCE = ROOT / "inputs/recovered/historical_training/evidence.zip"
REPOSITORY = "https://github.com/pvd232/rico-rebuild"
COMPACT = {
    "trial.json", "spec.json", "config.json", "replay.json", "replay9.json",
    "replay16.json", "remote.json", "receipt.sha", "checkpoint.sha",
    "checksums", "epochs.jsonl", "steps.jsonl", "init.json", "cache-build.json",
}
LIMIT = 1_000_000


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def git_matches(wanted: set[str]) -> dict[str, list[dict[str, str]]]:
    """Compare against exact committed bytes, never a mutable working file."""
    out = defaultdict(list)
    for line in git("ls-tree", "-r", "HEAD").decode().splitlines():
        metadata, name = line.split("\t", 1)
        if not name.endswith("/training.json"):
            continue
        blob = metadata.split()[-1]
        sha = digest(git("cat-file", "blob", blob))
        if sha in wanted:
            out[sha].append({"path": name, "git_blob": blob})
    return dict(out)


def verified_archive(artifact, item) -> Path:
    """Locate exact artifact bytes through the existing staging workspace or cache."""
    file = item["file"]
    expected = file["sha256"]
    workspace = Path(item["snapshot"].get("workspace", "/nonexistent"))
    path = file["path"].split("/artifacts/")[-1]
    candidates = (
        workspace / ".viper/workspaces" / artifact["run_id"] / "attempt-1/stages" / path,
        ROOT / ".viper/store/objects" / expected[:2] / expected,
    )
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size == file["bytes"]:
            with candidate.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == expected:
                    return candidate
    raise ValueError(f"catalog archive bytes unavailable: {artifact['run_id']} {path}")


def archive_members(path: Path):
    """Yield only training metadata members, not checkpoint payloads."""
    if is_zipfile(path):
        with ZipFile(path) as archive:
            for member in archive.infolist():
                if member.filename.endswith("/training.json") and not member.is_dir():
                    yield member.filename, archive.read(member)
    else:
        with tarfile.open(path) as archive:
            for member in archive:
                if member.isfile() and member.name.endswith("/training.json"):
                    with archive.extractfile(member) as stream:
                        yield member.name, stream.read()


def catalog_matches(wanted: set[str]):
    """Preserve exact evidence-member identity and the containing artifact receipt."""
    found = defaultdict(list)
    archives = 0
    with sqlite3.connect(f"file:{ROOT}/.viper/catalog.sqlite3?mode=ro", uri=True) as conn:
        for (raw,) in conn.execute("SELECT payload_json FROM artifacts"):
            item = json.loads(raw)
            for file in item["files"]:
                if not file["file"]["path"].endswith((".zip", ".tar", ".tgz", ".gz")):
                    continue
                path = verified_archive(item, file)
                archives += 1
                for name, data in archive_members(path):
                    sha = digest(data)
                    if sha in wanted:
                        found[sha].append({
                            "run_id": item["run_id"],
                            "artifact": item["artifact_name"],
                            "archive_sha256": file["file"]["sha256"],
                            "archive_member": name,
                        })
    return dict(found), archives


def parse(raw: bytes):
    """Read optional JSON without inventing structure for malformed logs."""
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except (UnicodeError, ValueError):
        return {}


def capture(item, tracked, archive: ZipFile) -> ExternalRun:
    """Capture bounded metadata from aliases under distinct names; retain exact bytes."""
    sha = item["sha256"]
    paths = [ACTIVITY / location for location in item["locations"]]
    candidates = [p for p in paths if p.is_file() and digest(p.read_bytes()) == sha]
    if not candidates:
        raise ValueError(f"training identity unavailable: {sha}")
    canonical = candidates[0]
    name = f"training_{sha}"
    raw = canonical.read_bytes()
    log = parse(raw)
    files = {f"{name}/training.json": raw}
    aliases = defaultdict(list)
    for p in candidates:
        for other in [p.parent / n for n in sorted(COMPACT)]:
            if not other.is_file() or other.stat().st_size > LIMIT:
                continue
            data = other.read_bytes()
            key = f"{name}/companions/{digest(data)}_{other.name}"
            files[key] = data
            aliases[key].append(other.relative_to(ACTIVITY).as_posix())

    source = None
    # Do not guess the training commit from a checkout's current HEAD.
    commits = {
        value for key, data in files.items()
        if key.endswith(("_trial.json", "_spec.json"))
        for field in ("source_commit", "commit")
        if isinstance((value := parse(data).get(field)), str)
        and len(value) in (40, 64) and all(c in "0123456789abcdef" for c in value)
    }
    if len(commits) == 1:
        commit = next(iter(commits))
        if subprocess.run(["git", "cat-file", "-e", commit + "^{commit}"],
                          cwd=ROOT, capture_output=True).returncode == 0:
            source = GitSource(repository=REPOSITORY, commit=commit)

    def finite(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

    # Explicit original replay metric fields may disagree across aliases. Record
    # a value only if all occurrences agree; no metric is being independently verified.
    metrics = defaultdict(set)
    for key, data in files.items():
        if key.endswith(("_replay.json", "_replay9.json", "_replay16.json")):
            record = parse(data)
            for metric in ("tune", "hold"):
                val = record.get(metric)
                if finite(val):
                    metrics[f"{key.rsplit('_', 1)[-1].removesuffix('.json')}_{metric}"].add(float(val))
    # Evidence does not establish an execution's status. Do not deduce success
    # merely from a nonempty log or a matched-epoch termination.
    observed = {
        key: log[key] for key in (
            "schema_version", "termination", "selected_epoch", "completed_passes",
            "propagation_depth", "HOLD_outcome_access",
        ) if key in log
    }
    refs = []
    for key, data in sorted(files.items()):
        archive.writestr(key, data)
        refs.append(SnapshotFileRef(path=key, bytes=len(data), sha256=digest(data)))
    seed = log.get("seed")
    return ExternalRun(
        original_id="rico/" + canonical.parent.relative_to(ACTIVITY).as_posix(),
        source=source,
        seed=seed if isinstance(seed, int) and not isinstance(seed, bool) else None,
        config={
            "training_sha256": sha,
            "original_locations": item["locations"],
            "git_matches": tracked,
            "observed_training_fields": observed,
            "companion_locations": dict(aliases),
        },
        status=log.get("status") if log.get("status") in ("succeeded", "failed", "cancelled") else "unknown",
        reported_metrics={k: next(iter(v)) for k, v in metrics.items() if len(v) == 1},
        evidence=tuple(refs),
    )


def main():
    inventory = json.loads((ROOT / "experiments/p7_checkin/training_inventory.json").read_text())["records"]
    wanted = {r["sha256"] for r in inventory}
    if len(wanted) != len(inventory) or len(wanted) != 199:
        raise ValueError("inventory identity mismatch")
    tracked = git_matches(wanted)
    matched, archive_count = catalog_matches(wanted)
    ledger = []
    records = {}
    with ZipFile(EVIDENCE, "w", ZIP_DEFLATED, compresslevel=4) as archive:
        for item in inventory:
            sha = item["sha256"]
            row = dict(item)
            row["git_matches"] = tracked.get(sha, [])
            row["catalog_members"] = matched.get(sha, [])
            if item["checkin_run_id"]:
                row["disposition"] = "verified_p7_checkin"
            elif sha in matched:
                row["disposition"] = "catalog_archive_member"
            else:
                key = f"training_{sha}"
                row["disposition"] = "git_retained_checkin" if sha in tracked else "external_checkin"
                row["output_name"] = key
                records[key] = capture(item, row["git_matches"], archive).model_dump(mode="json")
            ledger.append(row)
    report = {
        "schema_version": 1,
        "scope": "199 unique training.json byte identities, not asserted distinct original executions",
        "git_commit": git("rev-parse", "HEAD").decode().strip(),
        "verified_catalog_archives": archive_count,
        "records": ledger,
        "checkins": records,
    }
    (DEST / "reconciliation.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    from collections import Counter
    print("dispositions:", Counter(row["disposition"] for row in ledger))
    print("checkins:", len(records), "evidence bytes:", EVIDENCE.stat().st_size)


if __name__ == "__main__":
    main()
