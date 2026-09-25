"""Read-only source discovery before the preregistered nonlinear model sweep.

This is an inventory/preflight, NOT model training. It never promotes a model,
modifies an input graph, decodes HOLD truth, or treats occupancy as regulatory sign.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import time
from zipfile import ZipFile

import numpy as np

from rico.experiments import asymmetric_family64_oof as base

PATTERN = re.compile(r"alphagenome|alpha_genome|alpha-genome|v1869_ag|ag_film|ag_embeddings|ag_features", re.I)
PLAN = Path('experiments/regulatory_final_sweep/selection_contract.v1.json')
PARENT = base.EXP/'regulatory_source_additions_raw/36116051007'
SUMMARY_SHA = '5af68981e487070c8167139c6576c526c7e3e5c024013abb7288f93bd0f291d7'
PRUNE = {'.git', '.venv', 'venv', 'node_modules', '__pycache__', '.mypy_cache', '.pytest_cache'}


def atomic(path, obj):
    base.save_json(Path(path), obj)


def array_header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version in ((2, 0), (3, 0)):
        shape, order, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError('unsupported NPY header version')
    return {'shape': list(shape), 'dtype': str(dtype), 'fortran_order': bool(order),
            'object_dtype_not_loaded': bool(dtype.hasobject)}


def schema(path):
    if path.suffix == '.npz':
        with ZipFile(path) as z:
            result = {}
            for name in z.namelist():
                if name.endswith('.npy'):
                    with z.open(name) as stream:
                        result[name[:-4]] = array_header(stream)
            return result
    if path.suffix == '.npy':
        with path.open('rb') as stream:
            return array_header(stream)
    if path.suffix in ('.h5', '.h5ad'):
        import h5py
        result = {}
        with h5py.File(path, 'r') as f:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and len(result) < 100:
                    result[name] = {'shape': list(obj.shape), 'dtype': str(obj.dtype)}
            f.visititems(visit)
        return result
    return None


def local_inventory(out):
    roots = [base.PROD, base.EXP, Path('/home/machina/MANTRA'),
             Path('/home/machina/mantra'), Path('/home/machina/.cache/huggingface/hub')]
    records = []; errors = []; visited = 0; complete = True
    deadline = time.monotonic() + 180
    for root in roots:
        if not root.is_dir():
            continue
        for directory, subdirs, names in os.walk(root, followlinks=False):
            subdirs[:] = [n for n in subdirs if n not in PRUNE]
            if time.monotonic() > deadline or len(records) >= 3000:
                complete = False; break
            for name in names:
                visited += 1
                path = Path(directory)/name
                if not PATTERN.search(str(path)) or not path.is_file():
                    continue
                try:
                    stat = path.stat()
                    item = {'path': str(path), 'bytes': stat.st_size}
                    if stat.st_size <= 32*1024*1024:
                        item['sha256'] = base.sha(path)
                    item['schema'] = schema(path)
                    records.append(item)
                except Exception as exc:
                    errors.append({'path': str(path), 'error': type(exc).__name__})
        if not complete:
            break
    atomic(out/'local_alphagenome_inventory.json', {'roots': [str(x) for x in roots],
           'files_visited': visited, 'complete': complete, 'records': records, 'errors': errors})
    return records


def repository_inventory(out):
    records = []
    roots = [Path('src'), Path('experiments'), Path('scripts'), Path('configs'), Path('.github/workflows')]
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob('*'):
            if not path.is_file() or path.suffix not in ('.py', '.json', '.yaml', '.yml', '.toml', '.md'):
                continue
            if path.stat().st_size > 2*1024*1024 or path == Path(__file__):
                continue
            text = path.read_text(errors='replace')
            matched = [(i+1, line[:500]) for i, line in enumerate(text.splitlines())
                       if PATTERN.search(line) or re.search(r'hf_repo_id|huggingface\.co/(?:datasets/)?[\w-]+/[\w.-]+', line)]
            if matched:
                records.append({'path': str(path), 'sha256': base.sha(path), 'matches': matched[:20]})
    atomic(out/'repository_source_references.json', records)


def cloud_inventory(out):
    """Metadata only in the existing user's Viper namespace; no bucket-wide scan."""
    records = []; errors = []
    try:
        from google.cloud import storage
        client = storage.Client()
        if 'match_glob' not in inspect.signature(client.list_blobs).parameters:
            atomic(out/'viper_alphagenome_inventory.json', {'status': 'unsupported_glob', 'complete': False})
            return
        for glob in ('**/*[aA]lpha*', '**/*v1869*', '**/*ag_film*'):
            blobs = client.list_blobs('mantra-mlfg-prod-uscentral1-8e7a', prefix='viper/pvd232/',
                                      match_glob=glob, max_results=1000, timeout=90)
            for blob in blobs:
                records.append({'bucket': blob.bucket.name, 'name': blob.name,
                                'generation': str(blob.generation), 'bytes': blob.size,
                                'md5_hash': blob.md5_hash, 'crc32c': blob.crc32c})
    except Exception as exc:
        errors.append(type(exc).__name__)
    unique = {r['name']: r for r in records}
    atomic(out/'viper_alphagenome_inventory.json', {'records': list(unique.values()), 'errors': errors,
           'complete': False, 'qualification': 'name-filtered metadata inventory; hashed-only names may be missed'})


def hf_inventory(out):
    records = []; errors = []; repos = []
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        for repo_type, listing in [('dataset', api.list_datasets), ('model', api.list_models)]:
            for repo in listing(author='pvd232', limit=100):
                repos.append({'repo_id': repo.id, 'repo_type': repo_type})
        for r in repos:
            if not re.search(r'mantra|rico|alpha', r['repo_id'], re.I):
                continue
            try:
                info = api.repo_info(r['repo_id'], repo_type=r['repo_type'])
                revision = info.sha
                matches = []
                for entry in api.list_repo_tree(r['repo_id'], repo_type=r['repo_type'], revision=revision, recursive=True):
                    path = entry.path
                    if PATTERN.search(path):
                        matches.append({'path': path, 'size': getattr(entry, 'size', None),
                                        'blob_id': getattr(entry, 'blob_id', None)})
                records.append({**r, 'revision': revision, 'matches': matches})
            except Exception as exc:
                errors.append({**r, 'error': type(exc).__name__})
    except Exception as exc:
        errors.append({'error': type(exc).__name__})
    atomic(out/'legacy_hf_alphagenome_inventory.json', {'repositories': repos, 'records': records,
           'errors': errors, 'qualification': 'existing account credentials only; no source weights downloaded'})


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(); out = args.output
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(PLAN, out/'selection_contract.v1.json')
    data = base.load_inputs()  # Checks pinned inputs; does not decode HOLD truth.
    if base.sha(PARENT/'summary.json') != SUMMARY_SHA:
        raise ValueError('incumbent comparison receipt changed')
    atomic(out/'pinned_input_receipt.json', {'manifest': data['manifest'], 'parent_run': 36116051007,
           'parent_summary_sha256': SUMMARY_SHA, 'plan_sha256': base.sha(PLAN),
           'commit': os.environ.get('GITHUB_SHA'), 'run_id': os.environ.get('GITHUB_RUN_ID'),
           'hold_truth_decoded': False, 'source_graph_modified': False})
    local = local_inventory(out)
    repository_inventory(out)
    cloud_inventory(out)
    hf_inventory(out)
    receipt = {'status': 'inventory_complete_schema_review_required', 'local_candidates': len(local),
               'model_training_started': False, 'final_freeze_allowed': False,
               'alphagenome_semantics_verified': False,
               'artifacts': {p.name: base.sha(p) for p in out.iterdir() if p.is_file()}}
    atomic(out/'preflight_receipt.json', receipt)
    print('FINAL_SWEEP_PREFLIGHT', json.dumps(receipt), flush=True)

if __name__ == '__main__':
    main()
