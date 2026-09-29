"""Resolve hash-pinned merge inputs; no training or production mutation."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from viper.gcs import GcsProvider
from viper.references import GcsStageResultSnapshotRef

ROOT = Path('/home/machina/rico-controlstate-stopping-experiment')
OUT = ROOT / 'direct_mil_integration_inputs_20260929'
REV = '74918d786f42d8ebd4449af444209924d1e51614684fc1e7e34eb531685cb21f'
PREFIX = 'experiments/direct_mil_press_graph/36387342869/'
FILES = [
    'identities/split_go_learned/identity.npz',
    'identities/split_go_learned/metadata.json',
    'teachers/split_go_learned/keys.npz',
    'parent/fixed/response_targets.npz',
    'parent/fixed/decoder.npz',
    'parent/fixed/shifts.npz',
    'parent/labels/tune.npz',
    'parent/labels/hold.npz',
    'parent/archive/36304741914/teacher_inputs.npz',
    'arms/split_go_learned_e16_s123460/model.pt',
    'arms/split_go_learned_e16_s123460/tune.npz',
    'arms/split_go_learned_e16_s123460/hold.npz',
]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    free = shutil.disk_usage(ROOT).free
    snapshot = GcsStageResultSnapshotRef(kind='gcs', bucket='mantra-mlfg-prod-uscentral1-8e7a',
        prefix='viper', owner='pvd232', workspace='rico_rebuild', revision=REV)
    provider = GcsProvider(OUT, snapshot.bucket)
    manifest = {entry.path: entry for entry in provider.list_files(snapshot)}
    missing = sum(manifest[PREFIX + rel].bytes for rel in FILES
                  if not (OUT / 'a' / rel).exists())
    print('DISK', json.dumps({'free': free, 'missing_inputs': missing,
                            'reserve_for_sprint': 800_000_000}), flush=True)
    if free < missing + 800_000_000:
        raise RuntimeError('Insufficient space for selected inputs and bounded sprint')
    receipts = {}
    for rel in FILES:
        entry = manifest[PREFIX + rel]
        dest = OUT / 'a' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or sha(dest) != entry.sha256:
            provider.fetch_to_path(provider.file_ref(snapshot, entry.path), entry, dest)
        assert sha(dest) == entry.sha256
        receipts[rel] = {'sha256': entry.sha256, 'bytes': entry.bytes}
        if dest.suffix == '.npz':
            with np.load(dest, allow_pickle=False) as z:
                receipts[rel]['arrays'] = {k: [list(z[k].shape), str(z[k].dtype)] for k in z.files}
        print('INPUT', rel, json.dumps(receipts[rel]), flush=True)
    b = ROOT / 'fresh_response/36367378440-1'
    for name in ('fit_inputs.pt', 'inference_context.pt', 'graph_tensors.pt',
                 'teacher_cell_selection.npz', 'input_manifest.json', 'evaluation_arrays.npz'):
        path = b / name
        receipts['b/' + name] = {'path': str(path), 'sha256': sha(path)}
    fit = torch.load(b / 'fit_inputs.pt', map_location='cpu', weights_only=True)
    with np.load(OUT / 'a/parent/archive/36304741914/teacher_inputs.npz') as z:
        receipts['teacher_bag_equality'] = bool(np.array_equal(z['old_bags'], fit['bag'].numpy()))
        receipts['teacher_mask_equality'] = bool(np.array_equal(z['masks'], fit['mask'].numpy()))
    with np.load(OUT / 'a/parent/fixed/response_targets.npz') as z:
        receipts['teacher_coeff_equality'] = bool(np.array_equal(z['current_fit'], fit['memory'].numpy()))
        receipts['teacher_decoder_equality'] = bool(np.array_equal(z['decoder_current'], fit['decoder'].numpy()))
    print('CONTRACT', json.dumps({k: v for k, v in receipts.items() if k.startswith('teacher_')}), flush=True)
    result = {'snapshot': snapshot.model_dump(mode='json'), 'prefix': PREFIX,
        'files': receipts, 'free_bytes_before': free, 'gpu': torch.cuda.get_device_name()}
    (OUT / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
