"""Publish the acquired raw AG cache to the existing RICO Viper destination."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from viper._cloud import ViperCloudDestination, manifest_revision
from viper.gcs import GcsProvider
from viper.references import SnapshotFileRef


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(args):
    progress = json.loads((args.out / "cache/progress.json").read_text())
    if progress["status"] not in ("complete", "blocked", "paused_at_limit"):
        raise ValueError("Archive only after the acquisition process stops writing")
    files = sorted(
        p for p in args.out.rglob("*")
        if p.is_file() and p.suffix in (".json", ".npz", ".gz", ".py", ".sizes")
        and p.name != "cloud_results.ref.json"
    )
    prefix = "experiments/direct_mil_ag_acquisition/20260930/"
    entries = tuple(
        SnapshotFileRef(path=prefix + p.relative_to(args.out).as_posix(), sha256=sha(p), bytes=p.stat().st_size)
        for p in files
    )
    snapshot = GcsProvider(args.out, "mantra-mlfg-prod-uscentral1-8e7a").publish_revision(
        destination=ViperCloudDestination(owner="pvd232", workspace="rico_rebuild"),
        revision=manifest_revision(entries),
        sources={e.path: p for e, p in zip(entries, files, strict=True)},
        files=entries,
    )
    result = dict(
        snapshot=snapshot.model_dump(mode="json"), files=len(files),
        bytes=sum(e.bytes for e in entries), acquisition=progress,
        independent_remote_readback=False, training_performed=False,
    )
    (args.out / "cloud_results.ref.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
