"""Immutable receipts, hashes, and Viper Cloud publication for this campaign."""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
from pathlib import Path

BUCKET = 'mantra-mlfg-prod-uscentral1-8e7a'

def sha(path: str | Path) -> str:
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())

def write(path: str | Path, value: object) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)

def log(event: str, value: object) -> None:
    print(event, json.dumps(value, sort_keys=True, allow_nan=False), flush=True)

def hashes(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and not p.name.endswith(('.log', '.tmp'))
            and p != root / 'cloud_snapshot.ref.json'}

def verify_cloud(root: Path) -> dict:
    from viper.references import GcsStageResultSnapshotRef, SnapshotFileRef
    from viper.gcs import GcsProvider
    ref = read(root / 'cloud_snapshot.ref.json')
    snapshot = GcsStageResultSnapshotRef(**ref['snapshot'])
    provider = GcsProvider(root, snapshot.bucket)
    items = [SnapshotFileRef(path=ref['model_prefix'] + rel, sha256=digest,
                             bytes=(root / rel).stat().st_size)
             for rel, digest in hashes(root).items()]
    def check(item):
        provider.verify_file(provider.file_ref(snapshot, item.path), item)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(check, items))
    roundtrips = []
    for rel in ('frozen.json', 'checkpoints/response_x0.25/123457.pt'):
        data = provider.fetch(provider.file_ref(snapshot, ref['model_prefix'] + rel))
        expected = sha(root / rel)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Cloud download checksum mismatch: ' + rel)
        roundtrips.append({'path': rel, 'sha256': expected})
    return {'snapshot': ref['snapshot'], 'verified_cloud_files': len(items),
            'download_hash_verified': roundtrips, 'source_modified': False}

def publish(root: Path, prefix: str) -> dict:
    from viper._cloud import ViperCloudDestination, manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    files = []; sources = {}
    for rel, digest in hashes(root).items():
        p = root / rel
        item = SnapshotFileRef(path=prefix.rstrip('/') + '/' + rel,
                               sha256=digest, bytes=p.stat().st_size)
        files.append(item); sources[item.path] = p
    provider = GcsProvider(root, BUCKET)
    snapshot = provider.publish_revision(
        destination=ViperCloudDestination(owner='pvd232', workspace='rico_rebuild'),
        revision=manifest_revision(tuple(files)), sources=sources, files=tuple(files))
    def check(item):
        provider.verify_file(provider.file_ref(snapshot, item.path), item)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(check, files))
    result = {'snapshot': snapshot.model_dump(mode='json'), 'model_prefix': prefix.rstrip('/') + '/',
              'files': [x.model_dump(mode='json') for x in files],
              'all_cloud_files_verified': True, 'native_viper_stage_execution': False}
    write(root / 'cloud_snapshot.ref.json', result)
    return result
