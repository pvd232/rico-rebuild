"""Read-only runner/artifact preflight. This never trains or evaluates a model."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess

ROOT = Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_gap')
CONFIG = Path('configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json')
EXPECTED_COMMIT = 'c024b25d2a92b511161f4e95361f19fe298a43d7'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def local_path(cloud_path):
    prefix = 'experiments/direct_mil_press_graph/'
    if not cloud_path.startswith(prefix):
        raise ValueError('Unrecognized immutable artifact prefix')
    run, relative = cloud_path[len(prefix):].split('/', 1)
    if not run.isdigit():
        raise ValueError('Invalid source run')
    path = ROOT / (run + '-1') / relative
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Artifact path escapes experiment root')
    return path


def inspect_artifact(role, cloud_path, expected):
    path = local_path(cloud_path)
    result = {'role': role, 'cloud_path': cloud_path, 'local_path': str(path),
              'expected_sha256': expected, 'exists': path.is_file()}
    if result['exists']:
        result.update(bytes=path.stat().st_size, actual_sha256=digest(path))
        result['hash_matches'] = result['actual_sha256'] == expected
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if os.environ.get('GITHUB_ACTIONS') != 'true' or platform.node() != 'mantra-rico-l4':
        raise RuntimeError('Requires GitHub Actions on the requested mantra-rico-l4')
    cfg = json.loads(CONFIG.read_text())
    assert cfg['source_commit'] == EXPECTED_COMMIT
    assert cfg['canonical_seed'] == 123460 and cfg['teacher_epoch'] == 10 and cfg['student_epoch'] == 16
    rows = [inspect_artifact(k, v['path'], v['sha256']) for k, v in cfg['inputs'].items()]
    for seed, v in cfg['per_seed'].items():
        rows += [inspect_artifact('student_' + seed, v['student_checkpoint'], v['checkpoint_sha256']),
                 inspect_artifact('HOLD_prediction_' + seed, v['HOLD_prediction'], v['HOLD_prediction_sha256'])]
    # Prediction files are hashed as opaque bytes. No response labels are opened.
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                         text=True, capture_output=True, check=True).stdout.strip()
    assert 'L4' in gpu, gpu
    try:
        import torch
        runtime = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'CUDA_available': torch.cuda.is_available()}
    except ImportError:
        runtime = {'torch': None, 'CUDA_available': False}
    raw_paths = [ROOT / 'modern_descriptor_sources/source_arrays.npz',
                 ROOT / 'modern_descriptor_sources/alphagenome_raw.npz',
                 ROOT / 'modern_descriptor_sources/esmc_embeddings.npz',
                 ROOT / '36305782968-1/family_source_blocks.npz',
                 Path('/dev/shm/direct_mil_aligned_population/historical_atlas.h5ad'),
                 ROOT / 'materialized/teacher1500/matched_control_residual_cells.npy']
    result = {'kind': 'readiness_only_no_numerical_experiment', 'host': platform.node(), 'gpu': gpu, 'runtime': runtime,
              'source_commit': os.environ['GITHUB_SHA'], 'github_run_id': os.environ['GITHUB_RUN_ID'],
              'reference_config_sha256': digest(CONFIG), 'reference_viper': cfg['viper'],
              'immutable_artifacts': rows, 'all_reference_artifacts_present_and_match': all(r.get('hash_matches', False) for r in rows),
              'source_cache': [{'path': str(x), 'exists': x.is_file(), 'bytes': x.stat().st_size if x.is_file() else None} for x in raw_paths],
              'disk_free_bytes': shutil.disk_usage('/home/machina').free,
              'numerical_experiment_started': False, 'HOLD_response_truth_opened': False,
              'next_gate': 'Restore any missing exact artifacts, then fresh-process selected-model prediction parity; never approximate the reference.'}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'readiness.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    if any(r.get('hash_matches') is False for r in rows):
        raise RuntimeError('An existing immutable artifact hash differs; stop before experiment')


if __name__ == '__main__':
    main()
