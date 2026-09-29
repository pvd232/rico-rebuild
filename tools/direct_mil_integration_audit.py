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
    b = OUT / 'b'
    b.mkdir(exist_ok=True)
    b_snapshot = GcsStageResultSnapshotRef(kind='gcs', bucket=snapshot.bucket,
        prefix='viper', owner='pvd232', workspace='rico_rebuild',
        revision='908651d3a3c43b6754d38d6d7960ebd9ba67f946197af3863edf7af58961f810')
    b_path = 'experiments/direct_mil_varpro_episodic/36483787217-1/checkpoints/matrix_lr003_t123460_s123460_student32.pt'
    b_manifest = {v.path: v for v in provider.list_files(b_snapshot)}
    b_prefix = 'experiments/direct_mil_varpro_episodic/36483787217-1/'
    for name in ('fit_inputs.pt', 'inference_context.pt', 'graph_tensors.pt',
                 'teacher_cell_selection.npz', 'input_manifest.json', 'evaluation_arrays.npz'):
        entry = b_manifest[b_prefix + name]
        path = b / name
        if not path.exists() or sha(path) != entry.sha256:
            provider.fetch_to_path(provider.file_ref(b_snapshot, entry.path), entry, path)
        assert sha(path) == entry.sha256
        receipts['b/' + name] = {'path': str(path), 'sha256': entry.sha256,
            'snapshot': b_snapshot.model_dump(mode='json'), 'viper_path': entry.path}
    entry = b_manifest[b_path]
    dest = OUT / 'b_reference.pt'
    if not dest.exists() or sha(dest) != entry.sha256:
        provider.fetch_to_path(provider.file_ref(b_snapshot, entry.path), entry, dest)
    assert sha(dest) == '70a195e5b84ce3bfe62f7aa4f5846fc4aeeb06c26c990dba97a5ff0356201631'
    receipts['b_reference'] = {'sha256': entry.sha256, 'bytes': entry.bytes,
                             'snapshot': b_snapshot.model_dump(mode='json'), 'path': b_path}
    frozen = json.loads(Path('configs/frozen_direct_mil_fc_spectral_film_single_058_candidate_2026-09-27.json').read_text())
    artifact = frozen['artifacts']['graph_topology_and_donors']
    topology_snapshot = GcsStageResultSnapshotRef(**{k: artifact[k] for k in
        ('kind', 'bucket', 'prefix', 'owner', 'workspace', 'revision')})
    entry = next(v for v in provider.list_files(topology_snapshot) if v.path == artifact['path'])
    topology = b / 'graph_topology_and_donors.npz'
    if not topology.exists() or sha(topology) != entry.sha256:
        provider.fetch_to_path(provider.file_ref(topology_snapshot, entry.path), entry, topology)
    assert sha(topology) == artifact['sha256']
    receipts['b/graph_topology_and_donors.npz'] = {'path': str(topology), 'sha256': entry.sha256,
        'snapshot': topology_snapshot.model_dump(mode='json'), 'viper_path': entry.path}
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
