"""Cloud-verify cold workspace files before local eviction; retain restore refs."""

import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

from viper._cloud import GcsRepository, ViperCloudDestination
from viper.cloud import ViperCloud

root = Path("/home/machina/rico-viper-frozen128-20261002")
out = (
    root
    / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/storage_parallel_20261003"
)
out.mkdir(parents=True, exist_ok=True)
# The second instance was inspected idle. Refuse cleanup if a publisher appeared.
for proc in Path("/proc").glob("[0-9]*/cmdline"):
    try:
        cmd = proc.read_bytes()
    except (FileNotFoundError, PermissionError):
        continue
    if b"publish_shared_program_benchmark" in cmd and b"python" in cmd:
        raise RuntimeError("Training publisher is active")
cloud = ViperCloud(
    root, GcsRepository(bucket="mantra-mlfg-prod-uscentral1-8e7a", prefix="viper")
)
dest = ViperCloudDestination(owner="pvd232", workspace="rico_rebuild")
groups = defaultdict(list)
for p in (root / ".viper/workspaces").rglob("*"):
    if p.is_file() and not p.is_symlink() and p.stat().st_size >= 1024 * 1024:
        with p.open("rb") as f:
            h = hashlib.file_digest(f, "sha256").hexdigest()
        groups[h].append(p)
index = []
for h, paths in groups.items():
    key = "archive/parallel_l4_20261003/" + h + paths[0].suffix
    ref = cloud.resolved_files(dest, {key: paths[0]})[key]
    cloud.verify_file(ref)
    receipt = dict(
        sha256=h,
        reference=ref.model_dump(mode="json"),
        original_paths=[str(p.relative_to(root)) for p in paths],
    )
    (out / (h + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")
    for p in paths:
        with p.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == h
        p.with_name(p.name + ".viper.ref.json").write_text(
            json.dumps(receipt["reference"], indent=2) + "\n"
        )
        p.unlink()
    index.append(receipt)
    print("VERIFIED_EVICT", len(paths), ref.bytes, h, flush=True)
p = out / "restore_index.json"
p.write_text(json.dumps(index, indent=2) + "\n")
refs = cloud.resolved_files(dest, {str(p.relative_to(root)): p})
for ref in refs.values():
    cloud.verify_file(ref)
(out / "index_ref.json").write_text(
    json.dumps({k: v.model_dump(mode="json") for k, v in refs.items()}, indent=2)
)
print("DONE", len(groups), sum(len(g) for g in groups.values()), flush=True)
