"""Incremental, verified report publication and a two-host job exchange."""

import hashlib
import json
import os
import tarfile
import time
from pathlib import Path

from google.api_core.exceptions import NotFound, PreconditionFailed
from google.cloud import storage
from viper.cloud import ViperCloud
from viper.references import ResolvedFileRef

BUCKET = "mantra-mlfg-prod-uscentral1-8e7a"
PREFIX = "orchestration/rico_parallel_20261003"
SOURCE = "777440b6441b545e7dcbd89517b764781240a8b8"
NAME = "rico_clean_suite_20261003"
REL = (
    Path("archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup") / NAME
)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


class Exchange:
    def __init__(self):
        self.bucket = storage.Client().bucket(BUCKET)

    def get(self, key):
        try:
            return json.loads(self.bucket.blob(PREFIX + "/" + key).download_as_bytes())
        except NotFound:
            return None

    def put(self, key, value, create=False):
        self.bucket.blob(PREFIX + "/" + key).upload_from_string(
            json.dumps(value),
            content_type="application/json",
            **({"if_generation_match": 0} if create else {}),
        )

    def submit(self, label, architecture, seed):
        job = dict(
            label=label,
            architecture=architecture,
            seed=seed,
            source=SOURCE,
            name=NAME,
            minimum_passes=0,
            plateau_patience=3,
            predictor_passes=32,
        )
        existing = self.get("jobs/" + label + ".json")
        if existing is not None:
            if existing != job:
                raise ValueError("Conflicting remote assignment " + label)
        else:
            self.put("jobs/" + label + ".json", job, create=True)
        return job

    def jobs(self):
        return sorted(
            b.name.rsplit("/", 1)[-1][:-5]
            for b in self.bucket.list_blobs(prefix=PREFIX + "/jobs/")
            if b.name.endswith(".json")
        )


class IncrementalPublication:
    """Publish only changed identities; keep prior verified refs for unchanged files."""

    def publish(self):
        index = self.report / "incremental_cloud_receipts.json"
        previous = index if index.exists() else self.report / "cloud_receipts.json"
        prior = json.loads(previous.read_text()) if previous.exists() else {}
        # Per-arm native runs preserve large artifacts. This index covers small reports.
        files = {
            str(p.relative_to(self.root)): p
            for p in self.report.rglob("*")
            if p.is_file()
            and p.suffix in (".json", ".npz")
            and p.name not in ("cloud_receipts.json", "incremental_cloud_receipts.json")
        }
        changed = {
            k: p
            for k, p in files.items()
            if k not in prior or prior[k]["sha256"] != digest(p)
        }
        if changed:
            refs = self.cloud.resolved_files(self.destination, changed)
            for k, ref in refs.items():
                self.cloud.verify_file(ref)
                prior[k] = ref.model_dump(mode="json")
            write(index, prior)
        print(
            "INCREMENTAL_PUBLICATION",
            len(changed),
            "changed of",
            len(files),
            flush=True,
        )


def export_arm(suite, result):
    label = result["label"]
    exp = NAME + "_" + label.lower()
    root = suite.root
    paths = [
        root / REL / label,
        root / "experiments" / exp,
        root / "experiments" / (exp + "_truth"),
        root / "benchmarks" / (exp + ".spec.yaml"),
        root / (exp + "_result.json"),
    ]
    bundle = root / ("parallel_" + label + ".tar.gz")
    with tarfile.open(bundle, "w:gz") as archive:
        for p in paths:
            if p.exists():
                archive.add(
                    p,
                    arcname=str(p.relative_to(root)),
                    filter=lambda i: None if i.issym() or i.islnk() else i,
                )
    key = "parallel_suite_20261003/" + bundle.name
    ref = suite.cloud.resolved_files(suite.destination, {key: bundle})[key]
    suite.cloud.verify_file(ref)
    return dict(
        label=label,
        source=result["source"],
        config=result["config"],
        bundle=ref.model_dump(mode="json"),
        tune=result["tune"],
        completed_passes=result["completed_passes"],
        host=os.uname().nodename,
        finished_at=time.time(),
    )


def import_arm(suite, done):
    if done["source"] != suite.source:
        raise ValueError("Remote source differs")
    label = done["label"]
    exp = NAME + "_" + label.lower()
    bundle = suite.root / ("parallel_" + label + ".tar.gz")
    suite.cloud.fetch_to_path(ResolvedFileRef.model_validate(done["bundle"]), bundle)
    allowed = [
        str(REL / label),
        "experiments/" + exp,
        "experiments/" + exp + "_truth",
        "benchmarks/" + exp + ".spec.yaml",
        exp + "_result.json",
    ]
    with tarfile.open(bundle) as archive:
        members = archive.getmembers()
        for m in members:
            if not any(m.name == p or m.name.startswith(p + "/") for p in allowed):
                raise ValueError("Unexpected remote path " + m.name)
            target = suite.root / m.name
            if not target.resolve().is_relative_to(suite.root.resolve()):
                raise ValueError("Unsafe remote path")
            if not (m.isfile() or m.isdir()):
                raise ValueError("Unexpected remote member")
            if m.isfile() and target.exists():
                if hashlib.sha256(archive.extractfile(m).read()).hexdigest() != digest(
                    target
                ):
                    raise ValueError(
                        "Remote import would overwrite different evidence " + m.name
                    )
        archive.extractall(suite.root, members=members, filter="data")
    result = json.loads((suite.report / label / "result.json").read_text())
    if result["source"] != suite.source or result["config"] != done["config"]:
        raise ValueError("Remote receipt mismatch")
    write(suite.report / label / "parallel_import.json", done)
    return result


class AsyncIncrementalPublication(IncrementalPublication):
    """Seal immutable report snapshots on CPU while the next fit uses the GPU.

    Native training artifacts are already sealed by each publisher and verified
    by native eviction. Report snapshots remain local until their upload succeeds.
    """

    def publish(self):
        import shutil
        import tempfile
        from concurrent.futures import ThreadPoolExecutor

        if not hasattr(self, "_publisher"):
            self._publisher = ThreadPoolExecutor(max_workers=1)
            self._publication = None
        if self._publication is not None:
            if not self._publication.done():
                return  # flush or next arm publishes latest state
            self._publication.result()
            self._publication = None
        index = self.report / "incremental_cloud_receipts.json"
        previous = index if index.exists() else self.report / "cloud_receipts.json"
        prior = json.loads(previous.read_text()) if previous.exists() else {}
        files = {
            str(p.relative_to(self.root)): p
            for p in self.report.rglob("*")
            if p.is_file()
            and p.suffix in (".json", ".npz")
            and p.name not in ("cloud_receipts.json", "incremental_cloud_receipts.json")
        }
        changed = {
            k: p
            for k, p in files.items()
            if k not in prior or prior[k]["sha256"] != digest(p)
        }
        if not changed:
            return
        staging_root = self.root / ".viper/report-publication"
        staging_root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix="snapshot-", dir=staging_root))
        frozen = {}
        for k, p in changed.items():
            destination = staging / k
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, destination)
            frozen[k] = destination

        def upload():
            refs = self.cloud.resolved_files(self.destination, frozen)
            for k, ref in refs.items():
                self.cloud.verify_file(ref)
                prior[k] = ref.model_dump(mode="json")
            write(index, prior)
            shutil.rmtree(staging)
            print("ASYNC_PUBLICATION_VERIFIED", len(refs), flush=True)

        self._publication = self._publisher.submit(upload)

    def flush_publication(self):
        if getattr(self, "_publication", None) is not None:
            self._publication.result()
        self.publish()
        if self._publication is not None:
            self._publication.result()
        self._publisher.shutdown(wait=True)
