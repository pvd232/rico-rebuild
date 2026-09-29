"""Rescore all frozen FiLM parent runs on the integration truth without fitting."""
import json
import hashlib
from pathlib import Path

import numpy as np
from rico.eval.metrics import pearson_delta
from viper.gcs import GcsProvider
from viper.references import GcsStageResultSnapshotRef


def main():
    root = Path('/home/machina/rico-controlstate-stopping-experiment')
    out = root / 'direct_mil_integration_reference_summary_20260929'
    out.mkdir(exist_ok=True)
    receipt = json.loads(Path('configs/frozen_direct_mil_fresh_metric_rate003_2026-09-28.json').read_text())
    snap = GcsStageResultSnapshotRef(**receipt['reference_checkpoint']['snapshot'])
    provider = GcsProvider(out, snap.bucket)
    manifests = {}
    with np.load(root / 'direct_mil_integration_inputs_20260929/a/parent/labels/hold.npz') as z:
        truth = z['gene_delta']
    rows = []
    for checkpoint in receipt['all_primary_checkpoints']:
        snap = GcsStageResultSnapshotRef(**checkpoint['snapshot'])
        if snap.revision not in manifests:
            manifests[snap.revision] = {entry.path: entry for entry in provider.list_files(snap)}
        manifest = manifests[snap.revision]
        prefix = checkpoint['checkpoint'].rsplit('/checkpoints/', 1)[0] + '/'
        name = checkpoint['config'] + '_hold.npz'
        entry = manifest[prefix + 'predictions/' + name]
        dest = out / name
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != entry.sha256:
            provider.fetch_to_path(provider.file_ref(snap, entry.path), entry, dest)
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == entry.sha256
        with np.load(dest) as z:
            value = float(pearson_delta(z['gene_delta'], truth))
        rows.append(dict(teacher_seed=checkpoint['teacher_seed'], student_seed=checkpoint['student_seed'],
            original_HOLD=checkpoint['hold_PD'], common_truth_HOLD=value, prediction_sha256=entry.sha256,
            snapshot=snap.model_dump(mode='json')))
    result = dict(rows=rows,
        common_truth_mean=float(np.mean([r['common_truth_HOLD'] for r in rows])),
        common_truth_worst=float(min(r['common_truth_HOLD'] for r in rows)), no_parameter_fitting=True)
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
