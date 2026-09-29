"""Persist a verified integration candidate without moving production pointers."""
import argparse
import hashlib
import json
from pathlib import Path

from viper._cloud import ViperCloudDestination, manifest_revision
from viper.gcs import GcsProvider
from viper.references import SnapshotFileRef


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    verification = json.loads((out / 'runner_verification.json').read_text())
    assert verification['verified'] and verification['fresh_process']
    assert verification['max_error'] < 3e-6
    prefix = 'experiments/direct_mil_integration/' + out.name + '/'
    paths = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'cloud_results.ref.json')
    refs = tuple(SnapshotFileRef(path=prefix + p.relative_to(out).as_posix(), sha256=digest(p),
                                bytes=p.stat().st_size) for p in paths)
    provider = GcsProvider(out, 'mantra-mlfg-prod-uscentral1-8e7a')
    snapshot = provider.publish_revision(destination=ViperCloudDestination(owner='pvd232', workspace='rico_rebuild'),
        revision=manifest_revision(refs), sources={r.path: p for r, p in zip(refs, paths, strict=True)}, files=refs)
    for ref in refs:
        provider.verify_file(provider.file_ref(snapshot, ref.path), ref)
    result = dict(snapshot=snapshot.model_dump(mode='json'), prefix=prefix, files=len(refs),
                  bytes=sum(r.bytes for r in refs), all_cloud_files_verified=True)
    (out / 'cloud_results.ref.json').write_text(json.dumps(result, indent=2) + '\n')
    print('PUBLISHED', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
