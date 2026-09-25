"""Resume immutable residual-identity checkpoints after a metadata-order bug.

The training process constructed prior encoders in base.NAMES order. JSON's
sort_keys=True reordered the widths mapping before inference reconstruction,
which permuted the concatenation entering the learned fusion layer. Recover the
order preserved in each torch checkpoint instead; do not change weights, tensor
inputs, policies, or training. The source experiment and its code hashes remain
unchanged. Write all recovery outputs to a new run directory.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from rico.experiments import asymmetric_ridge_residual_ppi as experiment
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_ppi_soft_bias as prior

SOURCE = base.EXP / 'asymmetric_ridge_residual_ppi/36088470165'
SOURCE_COMMIT = '03fc57364ed9434b8d0d3cec2af5922f0cd72b76'
ORIGINAL_LOADER = experiment.load_model


def recovery_code() -> dict:
    return {**experiment.code(), str(Path(__file__)): base.sha(Path(__file__))}


def restore_model(record: dict, widths: dict) -> experiment.Model:
    path = Path(record['checkpoint_path'])
    if base.sha(path) != record['checkpoint_sha256']:
        raise RuntimeError('checkpoint hash changed')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    stored = payload['widths']
    if dict(stored) != dict(widths) or tuple(stored) != tuple(base.NAMES):
        raise RuntimeError('checkpoint prior widths/order do not match training contract')
    # A checkpoint dictionary preserves insertion order; the sorted JSON mapping
    # cannot be used as the semantic order of concatenated feature blocks.
    ordered = {name: widths[name] for name in stored}
    model = ORIGINAL_LOADER(record, ordered)
    if tuple(model.identity.sources) != tuple(stored):
        raise RuntimeError('encoder source order was not restored')
    if base.state_sha(model.state_dict()) != record['state_sha256']:
        raise RuntimeError('order repair changed parameter tensors')
    return model


def install_loader() -> None:
    experiment.load_model = restore_model


def check_recovery(out: Path) -> dict:
    plan = prior.read(out / 'recovery_plan.json')
    if plan['code'] != recovery_code():
        raise RuntimeError('recovery source code changed')
    if plan['source_freeze_sha256'] != base.sha(SOURCE / 'freeze.json'):
        raise RuntimeError('source freeze changed')
    if base.sha(out / 'freeze.json') != plan['source_freeze_sha256']:
        raise RuntimeError('copied selection freeze changed')
    frozen = prior.read(SOURCE / 'freeze.json')
    for rel, digest in frozen['artifact_hashes'].items():
        if base.sha(SOURCE / rel) != digest or base.sha(out / rel) != digest:
            raise RuntimeError('frozen source/copy mismatch: ' + rel)
    return plan


def prepare(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'recovery_plan.json').exists() or (out / 'freeze.json').exists():
        raise FileExistsError('refusing to replace recovery')
    if (SOURCE / 'prediction_manifest.json').exists() or (SOURCE / 'summary.json').exists():
        raise RuntimeError('source unexpectedly reached prediction freeze or HOLD scoring')
    frozen = prior.read(SOURCE / 'freeze.json')
    if len(frozen['records']) != 15:
        raise RuntimeError('expected all 15 completed training checkpoints')
    for rel, digest in frozen['artifact_hashes'].items():
        src = SOURCE / rel
        if base.sha(src) != digest:
            raise RuntimeError('source artifact drift: ' + rel)
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        if base.sha(dest) != digest:
            raise RuntimeError('copy hash mismatch: ' + rel)
    shutil.copy2(SOURCE / 'freeze.json', out / 'freeze.json')
    plan = dict(source_run='36088470165', source_commit=SOURCE_COMMIT,
        source_directory=str(SOURCE), source_freeze_sha256=base.sha(SOURCE / 'freeze.json'),
        records=frozen['records'], code=recovery_code(),
        correction='restore prior concatenation order from torch checkpoint widths, not sorted JSON widths',
        source_order=list(base.NAMES), json_order=list(frozen['construction']['widths']),
        optimizer_updates=0, new_model_selections=0, source_files_overwritten=False,
        hold_reporting='every frozen arm and seed',
        run_id=os.environ.get('GITHUB_RUN_ID'), commit=os.environ.get('GITHUB_SHA'))
    base.save_json(out / 'recovery_plan.json', plan)
    check_recovery(out)
    frozen, data, hold, arr, d = experiment.check(out)
    # Causal diagnostic on TUNE only: original loader versus order-restored loader.
    record = next(r for r in frozen['records'] if r['arm']=='self_residual' and r['seed']==base.SEEDS[0])
    bad = ORIGINAL_LOADER(record, frozen['construction']['widths'])
    bad_scores = base.correlation(experiment.prediction(bad,d,'tune',record['policy']),d['truth']).cpu().numpy()
    fixed = restore_model(record, frozen['construction']['widths'])
    fixed_scores = base.correlation(experiment.prediction(fixed,d,'tune',record['policy']),d['truth']).cpu().numpy()
    with np.load(out / str(record['seed']) / (record['arm']+'_tune.npz'),allow_pickle=False) as z:
        expected = z['scores'].copy()
    np.testing.assert_allclose(fixed_scores, expected, rtol=0, atol=1e-7)
    if float(np.max(np.abs(bad_scores-expected))) < .01:
        raise RuntimeError('did not reproduce original loader failure')
    # Sorting the metadata again must not change the recovered model or outputs.
    sorted_widths = json.loads(json.dumps(dict(frozen['construction']['widths']),sort_keys=True))
    another = restore_model(record, sorted_widths)
    with torch.no_grad():
        np.testing.assert_array_equal(fixed.identities(d).cpu().numpy(),another.identities(d).cpu().numpy())
    rows=[]
    for r in frozen['records']:
        model = restore_model(r, frozen['construction']['widths'])
        v = base.correlation(experiment.prediction(model,d,'tune',r['policy']),d['truth']).cpu().numpy()
        with np.load(out / str(r['seed']) / (r['arm']+'_tune.npz'),allow_pickle=False) as z:
            np.testing.assert_allclose(v,z['scores'],rtol=0,atol=1e-7)
        with torch.no_grad():
            identity = model.identities(d).cpu().numpy()
        with np.load(out / str(r['seed']) / (r['arm']+'_identity.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(identity,z['identity'])
            np.testing.assert_array_equal(arr['ids'],z['ids'])
        rows.append(dict(arm=r['arm'],seed=r['seed'],tune=float(v.mean()),state_sha256=r['state_sha256']))
    diagnostic = dict(source_order=list(base.NAMES),json_order=list(frozen['construction']['widths']),
        original_loader_max_abs_score_error=float(np.max(np.abs(bad_scores-expected))),
        restored_loader_max_abs_score_error=float(np.max(np.abs(fixed_scores-expected))),
        checkpoint_weights_unchanged=True,identity_replays_exact=len(rows),tune_replays=len(rows),
        metadata_roundtrip_invariance=True,optimizer_updates=0,new_model_selections=0,
        hold_truth_arrays_decoded=0,replays=rows)
    base.save_json(out / 'recovery_diagnostic.json', diagnostic)
    base.log('RESIDUAL_RECOVERY', diagnostic)


def run_phase(phase: str, out: Path) -> None:
    if phase == 'prepare':
        prepare(out)
        return
    check_recovery(out)
    install_loader()
    if phase == 'predict':
        experiment.predict(out)
    elif phase == 'score':
        experiment.score(out)
    elif phase == 'verify':
        experiment.verify(out)
        check_recovery(out)
        receipt=prior.read(out / 'verified_receipt.json')
        result=dict(status='verified',source_run='36088470165',source_commit=SOURCE_COMMIT,
            recovery_run=os.environ.get('GITHUB_RUN_ID'),recovery_commit=os.environ.get('GITHUB_SHA'),
            code=recovery_code(),source_freeze_sha256=base.sha(SOURCE/'freeze.json'),
            recovery_plan_sha256=base.sha(out/'recovery_plan.json'),
            recovered_verification_sha256=base.sha(out/'verified_receipt.json'),
            summary_sha256=base.sha(out/'summary.json'),
            models_replayed=receipt['models_replayed'],prediction_matrices=receipt['hold_prediction_matrices_replayed'],
            identities_exact=receipt['identity_artifacts_replayed'],
            source_unchanged=True,optimizer_updates=0,new_model_selections=0,hold_evaluated=True,promoted=False)
        base.save_json(out/'recovery_verified_receipt.json',result)
        base.log('RESIDUAL_RECOVERY_VERIFIED',result)
    else:
        raise ValueError('unknown phase')


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('prepare','predict','score','verify'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run_phase(args.phase,args.output)


if __name__=='__main__':
    main()
