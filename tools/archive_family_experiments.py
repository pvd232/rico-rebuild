"""Deferred Viper publication with content deduplication and verified receipts."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from viper._cloud import GcsRepository, ViperCloudDestination
from viper.cloud import ViperCloud
from viper.references import ResolvedFileRef

from rico.domain.mil.serialization import file_sha256

SUFFIXES = {".pt", ".npz", ".json", ".md", ".yaml", ".yml", ".tsv", ".log"}


def _collect_repository_files(files: dict[str, Path], root: Path) -> None:
    """Collect the files that identify an experiment source revision."""
    for repository in (root, Path("/home/machina/rico-learned-proxy")):
        if not repository.exists():
            continue
        for directory in (
            "inputs",
            "archive/references",
            "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup",
            "archive/reports/annotation_covariates",
            "archive/reports/final_modern_family",
            "archive/reports/family_decision",
        ):
            for path in (repository / directory).rglob("*"):
                if (
                    path.is_file()
                    and path.suffix in SUFFIXES
                    and "family_archive_sources" not in path.parts
                    and "upload" not in path.name
                    and "controller" not in path.name
                ):
                    files[
                        str(repository.name + "/" + str(path.relative_to(repository)))
                    ] = path


def inventory(root: Path) -> dict[str, Path]:
    files = {}
    _collect_repository_files(files, root)
    # Preserve source bytes required to reproduce the modern input preparation.
    preparation = root / "inputs/modern_annotation_sources/preparation.json"
    if preparation.exists():
        receipt = json.loads(preparation.read_text())
        for name, digest in receipt["annotation_source_hashes"].items():
            p = Path(name)
            if p.exists():
                assert file_sha256(p) == digest
                files["external/" + str(p).lstrip("/")] = p
        paths = [
            Path("/home/machina/rico/inputs/regenerated/gene_catalog.json"),
            Path(
                "/home/machina/rico-corum-isolation/inputs/corum_raw_sources/parent/fixed/family.npz"
            ),
            Path(
                "/home/machina/rico-corum-isolation/inputs/shared_program_external/biological_inputs.pt"
            ),
            Path(
                "/home/machina/rico-controlstate-stopping-experiment/direct_mil_1500_clean_recovery/sources/ppi_spectral.npz"
            ),
            Path(
                "/home/machina/rico-controlstate-stopping-experiment/grn_recovery_comparison/36109862564/features/ppi_joung_src.npz"
            ),
            Path("/home/machina/rico/inputs/regenerated/priors/corum.npz"),
        ]
        for path in paths:
            if path.exists():
                files["external/" + str(path).lstrip("/")] = path
    for pattern in (
        "*.md",
        "*_result.json",
        "experiments/**/resolved*.yaml",
        "benchmarks/**/*.yaml",
        "benchmarks/**/*.json",
    ):
        for p in root.glob(pattern):
            if p.is_file():
                files[root.name + "/" + str(p.relative_to(root))] = p
    return files


def _prepare_uploads(
    reuse: dict[str, ResolvedFileRef],
    root: Path,
    unique: dict[str, tuple[str, Path, int]],
) -> tuple[dict[str, ResolvedFileRef], dict[str, Path]]:
    """Reuse identified artifacts or copy and verify local inputs."""
    sources = {}
    refs = {}
    for digest, (name, path, _) in unique.items():
        if digest in reuse:
            refs[name] = reuse[digest]
            continue
        if not path.resolve().is_relative_to(root.resolve()):
            target = root / "inputs/family_archive_sources" / digest / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                try:
                    os.link(path.resolve(), target)
                except OSError:
                    shutil.copyfile(path, target)
            assert file_sha256(target) == digest
            path = target
        sources[name] = path
    return refs, sources


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--reuse-index", type=Path)
    p.add_argument("--trials-only", action="store_true")
    a = p.parse_args()
    root = Path.cwd()
    out = root / "archive/reports/family_archive" / a.label
    out.mkdir(parents=True, exist_ok=True)
    files = inventory(root)
    inodes = {}
    unique = {}
    aliases = {}
    tick = time.monotonic()
    if a.trials_only:
        files = {
            k: p
            for k, p in files.items()
            if "final_modern_family" not in p.parts
            and not any(
                "modern_family_no_hash_corum_proxy_removed_final" in s for s in p.parts
            )
        }
    for logical, path in sorted(files.items()):
        st = path.stat()
        key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        if key not in inodes:
            inodes[key] = file_sha256(path)
        digest = inodes[key]
        canonical = "family_archive/objects/" + digest + "/" + path.name
        if digest not in unique:
            unique[digest] = (canonical, path, st.st_size)
        aliases[logical] = unique[digest][0]
    stats = dict(
        logical_files=len(files),
        unique_files=len(unique),
        unique_bytes=sum(v[2] for v in unique.values()),
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        label=a.label,
        archive_script_sha256=file_sha256(Path(__file__)),
        trials_only=a.trials_only,
    )
    (out / "inventory.json").write_text(
        json.dumps(dict(stats=stats, aliases=aliases), indent=2) + "\n"
    )
    print("ARCHIVE_INVENTORY", json.dumps(stats), flush=True)
    if a.dry_run:
        return
    reuse = {}
    if a.reuse_index:
        prior = json.loads(a.reuse_index.read_text())
        assert prior["all_cloud_files_verified"]
        reuse = {
            v["sha256"]: ResolvedFileRef.model_validate(v)
            for v in prior["files"].values()
        }
    # Viper publication requires repository-local sources. Import authenticated
    # external bytes explicitly; hard links avoid redundant multi-GB copies.
    refs, sources = _prepare_uploads(reuse, root, unique)
    cloud = ViperCloud(
        root, GcsRepository(bucket="mantra-mlfg-prod-uscentral1-8e7a", prefix="viper")
    )
    destination = ViperCloudDestination(owner="pvd232", workspace="rico_rebuild")
    with (
        (out / "upload.log").open("a") as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        if sources:
            refs.update(cloud.resolved_files(destination, sources))
        for ref in refs.values():
            cloud.verify_file(ref)
        index = dict(
            stats=stats,
            all_cloud_files_verified=True,
            seconds=time.monotonic() - tick,
            files={
                name: refs[canonical].model_dump(mode="json")
                for name, canonical in aliases.items()
            },
        )
        (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
        published = cloud.resolved_files(
            destination, {str(out.relative_to(root) / "index.json"): out / "index.json"}
        )
        for ref in published.values():
            cloud.verify_file(ref)
        (out / "publication.json").write_text(
            json.dumps(
                {k: v.model_dump(mode="json") for k, v in published.items()}, indent=2
            )
            + "\n"
        )
    print(
        "ARCHIVE_VERIFIED",
        json.dumps(
            dict(
                stats,
                seconds=time.monotonic() - tick,
                receipt=str(out / "publication.json"),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
