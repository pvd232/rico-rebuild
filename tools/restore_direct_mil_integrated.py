"""Restore only the canonical serving bundle from its frozen Viper receipt."""
import argparse
import hashlib
import json
from pathlib import Path

from viper.gcs import GcsProvider
from viper.references import GcsStageResultSnapshotRef


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--receipt', type=Path,
        default=Path('configs/frozen_direct_mil_integrated_metric_prior_2026-09-29.json'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    receipt = json.loads(args.receipt.read_text())
    canonical = receipt['canonical']
    args.out.mkdir(parents=True, exist_ok=True)
    snapshot = GcsStageResultSnapshotRef(**canonical['snapshot'])
    provider = GcsProvider(args.out, snapshot.bucket)
    manifest = {entry.path: entry for entry in provider.list_files(snapshot)}
    for filename in ('student.pt', 'inputs.pt', 'manifest.json'):
        record = canonical['artifacts']['bundle/' + filename]
        entry = manifest[record['path']]
        assert entry.sha256 == record['sha256']
        target = args.out / filename
        if not target.exists() or sha(target) != entry.sha256:
            provider.fetch_to_path(provider.file_ref(snapshot, entry.path), entry, target)
        assert sha(target) == entry.sha256
    print(json.dumps(dict(bundle=str(args.out), canonical_seed=canonical['seed'],
                          files=3, verified=True)), flush=True)


if __name__ == '__main__':
    main()
