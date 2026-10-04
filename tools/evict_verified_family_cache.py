"""Free only transient Viper workspace files with verified cloud-identical bytes."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from viper._cloud import GcsRepository
from viper.cloud import ViperCloud
from viper.references import ResolvedFileRef


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--index", type=Path, action="append", required=True)
    a = p.parse_args()
    if not re.fullmatch("[A-Z0-9]+", a.run_id):
        raise ValueError("Invalid run ID")
    root = Path.cwd().resolve()
    confirmation = json.loads(
        (root / "archive/reports/final_modern_family/verification.json").read_text()
    )
    assert confirmation["viper"]["status"] == "verified", (
        "Do not evict a live verification workspace"
    )
    work = root / ".viper/workspaces" / a.run_id
    refs = {}
    for path in a.index:
        index = json.loads(path.read_text())
        assert index["all_cloud_files_verified"]
        refs.update(
            {
                v["sha256"]: ResolvedFileRef.model_validate(v)
                for v in index["files"].values()
            }
        )
    cloud = ViperCloud(
        root, GcsRepository(bucket="mantra-mlfg-prod-uscentral1-8e7a", prefix="viper")
    )
    before = shutil.disk_usage(root).free
    verified = set()
    removed = []
    unmatched = []
    for path in sorted(work.rglob("*")):
        if not path.is_file() or path.stat().st_size < 1000000:
            continue
        size = path.stat().st_size
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest not in refs:
            unmatched.append(dict(path=str(path.relative_to(root)), bytes=size))
            continue
        if digest not in verified:
            cloud.verify_file(refs[digest])
            verified.add(digest)
        removed.append(
            dict(
                path=str(path.relative_to(root)),
                bytes=size,
                sha256=digest,
                cloud_ref=refs[digest].model_dump(mode="json"),
            )
        )
        path.unlink()
    receipt = dict(
        run_id=a.run_id,
        scope="Transient workspace copies only; canonical inputs and unmatched files preserved",
        removed=removed,
        unmatched_preserved=unmatched,
        logical_bytes_removed=sum(r["bytes"] for r in removed),
        filesystem_free_bytes_before=before,
        filesystem_free_bytes_after=shutil.disk_usage(root).free,
    )
    out = (
        root
        / "archive/reports/final_modern_family/postverification_cache_eviction.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        "VERIFIED_CACHE_EVICTION",
        len(removed),
        receipt["logical_bytes_removed"],
        "bytes",
        flush=True,
    )


if __name__ == "__main__":
    main()
