"""Frozen HOLD reporting for the asymmetric-input Family64 cross-fit study.

No optimizer, checkpoint search, threshold search, or promotion. Freeze all nine
TUNE-selected models, construct and save all predictions before opening HOLD
truth, then score and independently replay. HOLD is an already-used developmental
benchmark; this evaluation does not restore an untouched-test claim.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_family64_stable as stable

LEGACY = stable.SOURCE
STABLE = base.EXP / 'asymmetric_family64_stable/36085871325'
STABLE_SUMMARY_SHA = 'f44ba10b14b002c6d02bb67b0a76257132b466f8799cfd933d34c1e621736e2f'
GROUPS = (
    ('original_asymmetric', LEGACY, 'historical', False),
    ('matched_bank_control', STABLE, 'fold_bank_control', True),
    ('stabilized_crossfit', STABLE, 'fold_oof_family', True),
)


def read_json(p: Path) -> dict:
    return json.loads(p.read_text())


def code() -> dict:
    return {**stable.code_receipt(), str(Path(__file__)): base.sha(Path(__file__))}


def source_check(data: dict) -> dict:
    legacy = stable.check_source(data)
    receipt = read_json(STABLE / 'resolved_artifact_spec.json')
    verified = read_json(STABLE / 'verified_receipt.json')
    if base.sha(STABLE / 'summary.json') != STABLE_SUMMARY_SHA or verified['status'] != 'verified':
        raise RuntimeError('stabilized source is changed or unverified')
    if receipt['inputs'] != data['manifest'] or receipt['code'] != stable.code_receipt():
        raise RuntimeError('stabilized source/input drift')
    for rel, expected in receipt['outputs'].items():
        if base.sha(STABLE / rel) != expected:
            raise RuntimeError('stabilized artifact drift: ' + rel)
    return dict(legacy=legacy, stable_summary_sha256=STABLE_SUMMARY_SHA,
                stable_receipt_sha256=base.sha(STABLE / 'resolved_artifact_spec.json'))


def freeze(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'freeze.json').exists():
        raise FileExistsError('will not replace a frozen evaluation')
    data = base.load_inputs()
    sources = source_check(data)
    records = []
    for name, folder, arm, stabilized in GROUPS:
        for seed in base.SEEDS:
            path = folder / str(seed) / (arm + '.pt')
            payload = torch.load(path, map_location='cpu', weights_only=False)
            row = read_json(folder / str(seed) / (arm + '.json'))
            if payload['best'] != row['best'] or base.state_sha(payload['state_dict']) != row['selected_state_sha256']:
                raise RuntimeError('checkpoint differs from TUNE selection')
            scores_path = folder / str(seed) / (arm + '_scores.npz')
            records.append(dict(name=name, seed=seed, path=str(path), sha256=base.sha(path),
                state_sha256=row['selected_state_sha256'], policy=payload['best'], stabilized=stabilized,
                tune_scores_path=str(scores_path), tune_scores_sha256=base.sha(scores_path)))
    manifest = dict(study='asymmetric_family64_hold_frozen', inputs=data['manifest'], sources=sources,
        code=code(), records=records, seeds=base.SEEDS, model='Q=[0,0,F], K=[0,observed Response64,F]; shared encoder',
        prediction='FIT matched-delta donor average plus FIT-trained predicted-control shift at penalty 0.1',
        hold_count=273, gene_count=5000, optimizer_updates=0, new_model_selections=0, promotion=False,
        evaluation_status='developmental HOLD previously used in the project; not an untouched test',
        source_scope='Family64 cross-fitting conditional on frozen full-FIT response geometry',
        run_id=os.environ.get('GITHUB_RUN_ID'), commit=os.environ.get('GITHUB_SHA'), frozen_unix=time.time())
    base.save_json(out / 'freeze.json', manifest)
    base.log('HOLD_FROZEN', dict(models=len(records), checkpoints=[dict(name=r['name'],seed=r['seed'],policy=r['policy'],sha256=r['sha256']) for r in records],
        optimizer_updates=0, new_model_selections=0, hold_truth_arrays_decoded=0))


def check_freeze(out: Path) -> tuple[dict, dict]:
    manifest = read_json(out / 'freeze.json')
    data = base.load_inputs()
    if manifest['inputs'] != data['manifest'] or manifest['code'] != code():
        raise RuntimeError('frozen code/input mismatch')
    if manifest['sources'] != source_check(data):
        raise RuntimeError('source receipts changed')
    for r in manifest['records']:
        if base.sha(Path(r['path'])) != r['sha256'] or base.sha(Path(r['tune_scores_path'])) != r['tune_scores_sha256']:
            raise RuntimeError('frozen checkpoint or TUNE scores changed')
    return manifest, data


def make_inputs(data: dict) -> dict:
    """Read only HOLD priors/axes/predicted controls, never observed HOLD responses."""
    stable.precise_math()
    with np.load(data['paths']['descriptor'], allow_pickle=False) as z:
        original_hold = z['feature_hold_proxy'][:,128:].copy()
        hold_axis = z['perts_hold'].astype(str)
    with np.load(data['paths']['family'], allow_pickle=False) as z:
        hold_ids = z['hgnc_ids_hold_proxy'].astype(str)
        axis_key = 'perts_hold_proxy' if 'perts_hold_proxy' in z.files else 'perts_hold'
        np.testing.assert_array_equal(z[axis_key].astype(str), hold_axis)
    if original_hold.shape != (273,64) or len(set(hold_ids)) != 273:
        raise ValueError('unexpected HOLD axis')
    if set(hold_ids) & (set(data['ids']) | set(data['tune_ids'])):
        raise ValueError('HOLD is not disjoint')
    catalog = base.load_gene_catalog(data['paths']['catalog'])
    catalog_rows = {g.hgnc_id:i for i,g in enumerate(catalog.genes)}
    indices = np.asarray([catalog_rows[x] for x in hold_ids],dtype=np.int64)
    parts = []
    for name in base.NAMES:
        block = base.load_prior_build(data['paths'][name], catalog=catalog)
        if tuple(block.hgnc_ids) != tuple(g.hgnc_id for g in catalog.genes):
            raise ValueError('HOLD prior order mismatch')
        parts.append(np.asarray(block.matrix,dtype=np.float32)[indices])
    hold_raw = np.concatenate(parts,axis=1)
    raw, _, widths = base.source_matrix(data)
    with np.load(STABLE / 'fold_family64.npz',allow_pickle=False) as z:
        target64 = z['target64'].copy()
        np.testing.assert_array_equal(z['ids'],data['ids'])
    # Deterministic regeneration of the existing FIT-only ridge, not a new fit policy.
    full, predicted_hold, stats = stable.stable_fit(raw,target64,np.arange(len(raw)),hold_raw,widths)
    with np.load(STABLE / 'normalizer_full.npz',allow_pickle=False) as z:
        for key in ('mean','std','scale'):
            np.testing.assert_array_equal(z[key],stats[key])
    with np.load(STABLE / 'inference_family64.npz',allow_pickle=False) as z:
        np.testing.assert_allclose(full,z['raw_fit'],rtol=0,atol=1e-7)
        stable_fit = z['fit'].copy(); stable_tune = z['tune'].copy()
        np.testing.assert_allclose(base.scale_family(full,full),stable_fit,rtol=0,atol=1e-6)
    stable_hold = base.scale_family(full,predicted_hold)
    with np.load(data['paths']['control'],allow_pickle=False) as z:
        np.testing.assert_array_equal(z['perts_hold'].astype(str),hold_axis)
        control_fit = z['ctrl19_fit'].copy()
        control_hold = (z['cluster_probability_hold'] @ z['cluster_decoder']).astype(np.float32)
    with np.load(data['paths']['target'],allow_pickle=False) as z:
        np.testing.assert_array_equal(z['perts_hold'].astype(str),hold_axis)
        shift_fit = z['gene_shift_fit'].copy()
        genes = z['response_gene_ids'].astype(str)
    shift = base._ridge_predict(control_fit,shift_fit,control_hold,.1).astype(np.float32)
    if shift.shape != (273,5000) or not np.isfinite(stable_hold).all():
        raise ValueError('invalid HOLD features/shift')
    return dict(original_fit=data['fit'][:,128:],original_tune=data['tune'][:,128:],original_hold=original_hold,
        stable_fit=stable_fit,stable_tune=stable_tune,stable_hold=stable_hold,hold_shift=shift,
        perts_hold=hold_axis,hgnc_ids_hold=hold_ids,response_gene_ids=genes)


def prediction(model: torch.nn.Module, q: torch.Tensor, k: torch.Tensor,
               values: torch.Tensor, shift: torch.Tensor, policy: dict) -> torch.Tensor:
    model.eval()
    regime = next(r for r in base.REGIMES if r[0] == policy['regime'])
    with torch.no_grad():
        similarity = model(q) @ model(k).T
        return base.weights(similarity,policy['topk'],regime) @ values + shift


def replay_predictions(record: dict, data: dict, inputs: dict) -> tuple[np.ndarray,np.ndarray]:
    base.configure_reproducible_torch(record['seed'],torch.device('cuda'),fast_cuda=True)
    tensor = lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
    prefix = 'stable_' if record['stabilized'] else 'original_'
    _, keys = base.views(tensor(inputs[prefix+'fit']),tensor(data['response']))
    ft, fh = tensor(inputs[prefix+'tune']), tensor(inputs[prefix+'hold'])
    qt = torch.cat((torch.zeros_like(ft),torch.zeros_like(ft),ft),dim=1)
    qh = torch.cat((torch.zeros_like(fh),torch.zeros_like(fh),fh),dim=1)
    payload = torch.load(record['path'],map_location='cpu',weights_only=False)
    if payload['best'] != record['policy'] or base.state_sha(payload['state_dict']) != record['state_sha256']:
        raise RuntimeError('frozen model state/policy mismatch')
    model = base.HopfieldEncoder(192,384,128).cuda()
    model.load_state_dict(payload['state_dict']); model.requires_grad_(False)
    tune_pred = prediction(model,qt,keys,tensor(data['values']),tensor(data['shift']),record['policy'])
    tune_scores = base.correlation(tune_pred,tensor(data['truth'])).cpu().numpy()
    with np.load(record['tune_scores_path'],allow_pickle=False) as z:
        np.testing.assert_array_equal(z['perts_tune'],data['tune_axis'])
        np.testing.assert_allclose(tune_scores,z['scores'],rtol=0,atol=1e-7)
    hold_pred = prediction(model,qh,keys,tensor(data['values']),tensor(inputs['hold_shift']),record['policy']).cpu().numpy()
    if base.state_sha(model.state_dict()) != record['state_sha256']:
        raise RuntimeError('inference changed model parameters')
    return hold_pred,tune_scores


def prediction_path(out: Path, r: dict) -> Path:
    return out / str(r['seed']) / (r['name']+'_prediction.npz')


def predict(out: Path) -> None:
    if (out/'prediction_manifest.json').exists():
        raise FileExistsError('will not replace frozen predictions')
    manifest,data = check_freeze(out)
    inputs = make_inputs(data)
    np.savez_compressed(out/'inference_inputs.npz',**inputs)
    records = []
    for r in manifest['records']:
        p,v = replay_predictions(r,data,inputs)
        path = prediction_path(out,r); path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path,prediction=p,tune_scores=v,perts_hold=inputs['perts_hold'],response_gene_ids=inputs['response_gene_ids'])
        records.append(dict(name=r['name'],seed=r['seed'],tune_pd=float(v.mean()),prediction_sha256=base.digest(p)))
    outputs = {str(p.relative_to(out)):base.sha(p) for p in out.rglob('*') if p.is_file() and p.suffix!='.log'}
    receipt = dict(status='predictions_frozen',freeze_sha256=base.sha(out/'freeze.json'),outputs=outputs,records=records,
        prediction_count=len(records),hold_truth_arrays_decoded=0,completed_unix=time.time())
    base.save_json(out/'prediction_manifest.json',receipt)
    base.log('HOLD_PREDICTIONS_FROZEN',dict(prediction_count=len(records),hold_truth_arrays_decoded=0,tune_replays=records))


def check_predictions(out: Path) -> dict:
    receipt = read_json(out/'prediction_manifest.json')
    if receipt['status']!='predictions_frozen' or base.sha(out/'freeze.json')!=receipt['freeze_sha256']:
        raise RuntimeError('prediction freeze invalid')
    for rel,expected in receipt['outputs'].items():
        if base.sha(out/rel)!=expected:
            raise RuntimeError('prediction artifact drift: '+rel)
    return receipt


def get_truth(data: dict, inputs: dict) -> np.ndarray:
    with np.load(data['paths']['scoring'],allow_pickle=False) as z:
        np.testing.assert_array_equal(z['perts_hold'].astype(str),inputs['perts_hold'])
        np.testing.assert_array_equal(z['response_gene_ids'].astype(str),inputs['response_gene_ids'])
        truth = z['global_delta_hold'].copy()
    if truth.shape!=(273,5000) or not np.isfinite(truth).all():
        raise ValueError('invalid HOLD truth')
    return truth


def row_corr64(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    a=pred.astype(np.float64); b=truth.astype(np.float64)
    a-=a.mean(1,keepdims=True); b-=b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-8)


def score(out: Path) -> None:
    if (out/'summary.json').exists():
        raise FileExistsError('HOLD already scored; use verify instead')
    frozen,data=check_freeze(out); check_predictions(out)
    with np.load(out/'inference_inputs.npz',allow_pickle=False) as z:
        inputs={k:z[k].copy() for k in z.files}
    truth=get_truth(data,inputs)  # first observed HOLD array in the evaluation
    scores={}; rows=[]
    for r in frozen['records']:
        with np.load(prediction_path(out,r),allow_pickle=False) as z:
            p=z['prediction'].copy()
        v=base.correlation(torch.as_tensor(p,device='cuda'),torch.as_tensor(truth,device='cuda')).cpu().numpy()
        np.testing.assert_allclose(v,row_corr64(p,truth),rtol=0,atol=5e-7)
        value=float(v.mean())
        if r['name']=='original_asymmetric' and r['seed']==123457 and abs(value-.5707383155822754)>1e-6:
            raise RuntimeError('original asymmetric HOLD did not reproduce: '+str(value))
        path=out/str(r['seed'])/(r['name']+'_hold_scores.npz')
        np.savez_compressed(path,scores=v,perts_hold=inputs['perts_hold'])
        scores.setdefault(r['name'],[]).append(v.astype(np.float64))
        row=dict(name=r['name'],seed=r['seed'],tune_pd=r['policy']['tune_pd'],hold_pd=value,policy=r['policy'])
        rows.append(row);base.log('FROZEN_HOLD_ROW',row)
    aggregate=[]
    for name,_,_,_ in GROUPS:
        sub=[r for r in rows if r['name']==name]
        values=[r['hold_pd'] for r in sub]
        aggregate.append(dict(name=name,canonical_hold=values[0],mean_hold=float(np.mean(values)),
            per_seed_hold=values,std_across_seeds=float(np.std(values)),
            canonical_tune=sub[0]['tune_pd'],mean_tune=float(np.mean([r['tune_pd'] for r in sub]))))
    index=np.random.default_rng(718).integers(0,273,size=(10000,273));contrasts=[]
    for a,b in [('stabilized_crossfit','original_asymmetric'),('stabilized_crossfit','matched_bank_control'),('matched_bank_control','original_asymmetric')]:
        delta=np.stack(scores[a])-np.stack(scores[b]);m=delta.mean(0)
        contrasts.append(dict(candidate=a,reference=b,mean_delta=float(m.mean()),per_seed_delta=delta.mean(1).tolist(),
            conditional_95pct=np.quantile(m[index].mean(1),[.025,.975]).tolist()))
    summary=dict(aggregate=aggregate,contrasts=contrasts,results=rows,hold_evaluated=True,optimizer_updates=0,new_model_selections=0,
        promoted=False,run_id=os.environ.get('GITHUB_RUN_ID'),source_runs=['36084977206','36085871325'],
        qualification='All checkpoints/policies selected on TUNE before scoring; HOLD was previously used in project development. Bootstrap conditional on fixed seeds/models; not selection-adjusted.',
        freeze_sha256=base.sha(out/'freeze.json'),prediction_manifest_sha256=base.sha(out/'prediction_manifest.json'))
    base.save_json(out/'summary.json',summary);base.log('FROZEN_HOLD_SUMMARY',summary)


def verify(out: Path) -> None:
    frozen,data=check_freeze(out);receipt=check_predictions(out)
    regenerated=make_inputs(data)
    with np.load(out/'inference_inputs.npz',allow_pickle=False) as z:
        for key in z.files:
            np.testing.assert_array_equal(z[key],regenerated[key])
    truth=get_truth(data,regenerated); summary=read_json(out/'summary.json');replays=[]
    for r in frozen['records']:
        p,t=replay_predictions(r,data,regenerated)
        with np.load(prediction_path(out,r),allow_pickle=False) as z:
            np.testing.assert_array_equal(z['prediction'],p)
            np.testing.assert_allclose(z['tune_scores'],t,rtol=0,atol=1e-7)
        v=row_corr64(p,truth)
        with np.load(out/str(r['seed'])/(r['name']+'_hold_scores.npz'),allow_pickle=False) as z:
            np.testing.assert_allclose(z['scores'],v,rtol=0,atol=5e-7)
            np.testing.assert_array_equal(z['perts_hold'],regenerated['perts_hold'])
        row=next(x for x in summary['results'] if x['name']==r['name'] and x['seed']==r['seed'])
        if abs(row['hold_pd']-float(v.mean()))>5e-7: raise RuntimeError('reported score mismatch')
        replays.append(dict(name=r['name'],seed=r['seed'],hold_pd_float64=float(v.mean())))
    outputs={str(p.relative_to(out)):base.sha(p) for p in out.rglob('*') if p.is_file() and p.suffix!='.log'}
    final=dict(status='verified',run_id=os.environ.get('GITHUB_RUN_ID'),inputs_checked=len(data['manifest']),
        prediction_replays=len(replays),predictions_exact=True,independent_numpy_scores=True,
        source_hash_checks=True,predictions_frozen_before_truth=True,optimizer_updates=0,new_model_selections=0,
        promoted=False,summary_sha256=base.sha(out/'summary.json'),outputs=outputs,replays=replays)
    base.save_json(out/'verified_receipt.json',final)
    base.log('FROZEN_HOLD_VERIFIED',{k:v for k,v in final.items() if k!='outputs'})


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('freeze','predict','score','verify'))
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    {'freeze':freeze,'predict':predict,'score':score,'verify':verify}[args.phase](args.output)


if __name__=='__main__':
    main()
