"""Publish the selected sprint and input dependencies through ViperCloud."""

import json
from pathlib import Path

from viper._cloud import GcsRepository, ViperCloudDestination
from viper.cloud import ViperCloud
from viper.references import ResolvedFileRef

from rico.domain.shared_program.serialization import file_sha256


def main():
    root = Path.cwd().resolve()
    prior_path = root / "archive/reports/family_archive/primary/index.json"
    prior = json.loads(prior_path.read_text())
    assert prior["all_cloud_files_verified"]
    known = {
        v["sha256"]: ResolvedFileRef.model_validate(v) for v in prior["files"].values()
    }
    folders = (
        "inputs/family64_no_corum_all",
        "inputs/modern_annotation_sources",
        "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/family64_no_corum_all_20261004_s123464",
        "archive/reports/family64_no_corum_20261004",
    )
    files = {
        str(p.relative_to(root)): p
        for folder in folders
        for p in (root / folder).iterdir()
        if p.is_file()
        and p.name != "publication.log"
        and p.suffix in (".json", ".npz", ".pt", ".md", ".log")
    }
    files[str(prior_path.relative_to(root))] = prior_path
    refs, uploads = {}, {}
    for name, path in files.items():
        digest = file_sha256(path)
        if digest in known:
            refs[name] = known[digest]
        else:
            uploads[name] = path
    cloud = ViperCloud(
        root, GcsRepository(bucket="mantra-mlfg-prod-uscentral1-8e7a", prefix="viper")
    )
    destination = ViperCloudDestination(owner="pvd232", workspace="rico_rebuild")
    if uploads:
        refs.update(cloud.resolved_files(destination, uploads))
    for ref in refs.values():
        cloud.verify_file(ref)
    out = root / "archive/reports/family64_no_corum_archive"
    out.mkdir(parents=True, exist_ok=True)
    index = out / "index.json"
    index.write_text(
        json.dumps(
            dict(
                all_cloud_files_verified=True,
                files={k: v.model_dump(mode="json") for k, v in refs.items()},
            ),
            indent=2,
        )
        + "\n"
    )
    published = cloud.resolved_files(destination, {str(index.relative_to(root)): index})
    for ref in published.values():
        cloud.verify_file(ref)
    (out / "publication.json").write_text(
        json.dumps(
            {k: v.model_dump(mode="json") for k, v in published.items()}, indent=2
        )
        + "\n"
    )
    print("NO_CORUM_INPUTS_ARCHIVED", len(refs), "verified files", flush=True)


if __name__ == "__main__":
    main()
