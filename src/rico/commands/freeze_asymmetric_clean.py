"""Fit, independently replay and pin the asymmetric Hopfield on the MIL freeze.

One unchanged architecture, three reproducibility seeds, no architecture sweep.
The MIL stack is reused byte-for-byte; no upstream stage is recomputed.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from rico.domain.asymmetric_hopfield import FrozenAsymmetricHopfield, REGIMES, TOPKS, file_sha, views, weights
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch
from rico.experiments.clean_mil_ablation import _ridge_predict

EXP = Path('/home/machina/rico-controlstate-stopping-experiment')
MIL = EXP / 'direct_mil_1500_clean_recovery'
LOCK = Path('configs/frozen_direct_mil_1500_clean_2026-09-25.json')
SEEDS = (123457, 123458, 123459)


def write(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def corr(pred, truth):
    a = pred - pred.mean(1, keepdim=True); b = truth - truth.mean(1, keepdim=True)
    return (a*b).sum(1) / (a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-8)


def numpy_corr(pred, truth):
    a, b = np.asarray(pred, np.float64), np.asarray(truth, np.float64)
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a*b).sum(1) / np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1), 1e-12)


def manifest_files(out):
    return {str(p.relative_to(out)): file_sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.suffix != '.log'}


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    lock = json.loads(LOCK.read_text()); paths = {
        'family64': MIL/'stack/family64.npz',
        'ctrl19': MIL/'stack/ctrl19_holdout.npz',
        'response_bundle': MIL/'stack/response_target_bundle.npz',
        'control_state': EXP/'states/1500/control_state.npz',
    }
    for name, path in paths.items():
        if file_sha(path) != lock['stack'][name+'_sha256']:
            raise ValueError('MIL alignment failed: ' + name)
    graph = json.loads((MIL/'family64_source_contract.json').read_text())
    for name in ('ppi','grn'):
        if file_sha(Path(graph[name+'_source'])) != graph[name+'_sha256']:
            raise ValueError('Clean prior changed: ' + name)
    state = json.loads((EXP/'states/1500/control_state.json').read_text())
    if state['solver']['completed_iterations'] != 1500:
        raise ValueError('Not the requested 1500-step state')
    source_dir = out/'shared_mil'; source_dir.mkdir()
    extra = [LOCK, MIL/'family64_source_contract.json', MIL/'clean_graph_source_receipt.json',
             MIL/'stack/ctrl19_holdout.json', MIL/'stack/response_target_bundle.json',
             EXP/'states/1500/control_state.json']
    sources = {k:{'path':str(p),'sha256':file_sha(p)} for k,p in paths.items()}
    for path in list(paths.values()) + extra:
        shutil.copy2(path, source_dir/path.name)
    for name in ('ppi','grn'):
        shutil.copy2(Path(graph[name+'_source']),source_dir/(name+'_prior.npz'))
    alignment = {'status':'exact_shared_MIL_inputs','sources':sources,'mil_lock_sha256':file_sha(LOCK),
        'control_steps':1500,'control_solver_converged':state['solver']['converged'],
        'clean_priors':graph,'no_upstream_rebuild':True,'MIL_training_or_weights_modified':False}
    write(out/'alignment.json',alignment)
    (out/'source_lock.yaml').write_text(yaml.safe_dump(alignment,sort_keys=True))
    family = {}; perts = {}; ids = {}
    with np.load(paths['family64'], allow_pickle=False) as z:
        for split,key in (('fit','fit'),('tune','tune'),('hold','hold_proxy')):
            family[split]=z['family64_'+key].copy(); perts[split]=z['perts_'+key].astype(str)
            ids[split]=z['hgnc_ids_'+key].astype(str)
    with np.load(paths['response_bundle'], allow_pickle=False) as z:
        for s in family: np.testing.assert_array_equal(perts[s],z['perts_'+s].astype(str))
        coefficient=z['coefficient_targets_fit'].copy(); values=z['matched_delta_fit'].copy()
        response_key_source=z['control_coefficients_fit'].astype(np.float32,copy=True)
        fit_shift=z['gene_shift_fit'].copy(); tune_shift_truth=z['gene_shift_tune'].copy()
        genes=z['response_gene_ids'].astype(str)
    control={}
    with np.load(paths['ctrl19'],allow_pickle=False) as z:
        for s in family: np.testing.assert_array_equal(perts[s],z['perts_'+s].astype(str))
        control['fit']=z['ctrl19_fit'].copy()
        for s in ('tune','hold'):
            control[s]=(z['cluster_probability_'+s]@z['cluster_decoder']).astype(np.float32)
    scoring=EXP/'strict_fit_only_1500/global_control_scoring_truth.npz'
    with np.load(scoring,allow_pickle=False) as z:
        for s in family: np.testing.assert_array_equal(perts[s],z['perts_'+s].astype(str))
        np.testing.assert_array_equal(genes,z['response_gene_ids'].astype(str))
        truth=z['global_delta_tune'].copy()  # HOLD truth is not decoded here.
    if tuple(map(len,(family['fit'],family['tune'],family['hold'])))!=(1427,357,273):
        raise ValueError('Unexpected split sizes')
    if any(set(ids[a])&set(ids[b]) for a,b in (('fit','tune'),('fit','hold'),('tune','hold'))):
        raise ValueError('Split overlap')
    # Preserve Hopfield's historical key view. MIL shares the upstream bundle,
    # not its separate response-cell projection. KL supervision remains coefficient_targets_fit.
    _,_,vh=np.linalg.svd(response_key_source,full_matrices=False)
    response_basis=vh[:64].T.astype(np.float32); response=response_key_source@response_basis
    rmean=response.mean(0,keepdims=True); rscale=np.maximum(response.std(0,keepdims=True),1e-6)
    fmean=family['fit'].mean(0,keepdims=True); fscale=np.maximum(family['fit'].std(0,keepdims=True),1e-6)
    fam={s:(1.4*(v-fmean)/fscale).astype(np.float32) for s,v in family.items()}
    r=(.8*(response-rmean)/rscale).astype(np.float32)
    # Repeat MIL's deployed shift calibration, not observed TUNE shift routing.
    shift_rows=[]
    for penalty in (.1,1.,10.,100.,1000.,10000.,100000.):
        pred=_ridge_predict(control['fit'],fit_shift,control['tune'],penalty)
        shift_rows.append({'penalty':penalty,'tune_rowcorr':float(numpy_corr(pred,tune_shift_truth).mean())})
    penalty=max(shift_rows,key=lambda r:r['tune_rowcorr'])['penalty']
    x=np.concatenate((control['fit'].astype(np.float64),np.ones((len(control['fit']),1))),axis=1)
    reg=penalty*np.eye(x.shape[1]);reg[-1,-1]=0
    beta=np.linalg.solve(x.T@x+reg,x.T@np.asarray(fit_shift,np.float64))
    shifts={}
    for s in ('tune','hold'):
        shifts[s]=(np.concatenate((control[s].astype(np.float64),np.ones((len(control[s]),1))),axis=1)@beta).astype(np.float32)
        np.testing.assert_array_equal(shifts[s],_ridge_predict(control['fit'],fit_shift,control[s],penalty))
    write(out/'shift_contract.json',{'penalty':penalty,'candidates':shift_rows,
        'tune_and_hold_control':'predicted cluster probabilities @ MIL cluster decoder',
        'tune_and_hold_shift':'FIT-fitted ridge from predicted control; no observed query shift',
        'MIL_shift_helper_exact':True,'scoring_path':str(scoring),'scoring_sha256':file_sha(scoring)})
    tensors={s:views(torch.from_numpy(fam[s])).numpy() for s in fam}
    key=views(torch.from_numpy(fam['fit']),torch.from_numpy(r)).numpy()
    historical = EXP/'family64_compact_retune/r1e5_p0125'
    with np.load(historical/'response_target_bundle.npz') as h, np.load(historical/'cluster64.npz') as desc:
        hc=h['control_coefficients_fit'].astype(np.float32,copy=True)
        _,_,hvh=np.linalg.svd(hc,full_matrices=False)
        hr=hc@hvh[:64].T.astype(np.float32)
        rebuilt=(.8*(hr-hr.mean(0,keepdims=True))/np.maximum(hr.std(0,keepdims=True),1e-6)).astype(np.float32)
        np.testing.assert_array_equal(rebuilt,desc['feature_fit'][:,64:128])
    parent=EXP/'frozen_asymmetric_clean/36138438188'
    with np.load(parent/'inference.npz') as old:
        for name,arr in [('family_mean',fmean),('family_scale',fscale),('shift_beta',beta),('values',values)]:
            np.testing.assert_array_equal(old[name],arr)
        np.testing.assert_array_equal(old['key_fit'][:,:64],key[:,:64])
        np.testing.assert_array_equal(old['key_fit'][:,128:],key[:,128:])
    with np.load(parent/'queries.npz') as old:
        for part in family:
            np.testing.assert_array_equal(old['family_'+part],family[part])
            np.testing.assert_array_equal(old['control_'+part],control[part])
    audit={'parent_run':36138438188,'historical_key_source':'control_coefficients_fit',
        'incorrect_parent_key_source':'coefficient_targets_fit','training_target_unchanged':'coefficient_targets_fit',
        'historical_descriptor_reproduction_max_abs':0.0,'all_other_model_input_arrays_exact':True,
        'historical_target_sha256':file_sha(historical/'response_target_bundle.npz'),
        'historical_descriptor_sha256':file_sha(historical/'cluster64.npz'),
        'parent_inference_sha256':file_sha(parent/'inference.npz'),
        'intervention':'Restore historical response-key field and float32 SVD; no source/architecture/hyperparameter sweep'}
    write(out/'response_key_restoration.json',audit)
    (out/'response_key_restoration.yaml').write_text(yaml.safe_dump(audit,sort_keys=True))
    np.savez_compressed(out/'inference.npz',family_mean=fmean,family_scale=fscale,shift_beta=beta,
        response_basis=response_basis,response_mean=rmean,response_scale=rscale,key_fit=key,values=values,
        gene_ids=genes,fit_ids=ids['fit'])
    np.savez_compressed(out/'queries.npz',**{'family_'+s:v for s,v in family.items()},
        **{'control_'+s:v for s,v in control.items()},**{'perts_'+s:v for s,v in perts.items()},
        **{'hgnc_'+s:v for s,v in ids.items()})
    np.savez_compressed(out/'training.npz',coefficient=coefficient,tune_truth=truth,
                        **{'query_'+s:v for s,v in tensors.items()},tune_shift=shifts['tune'])
    print('ALIGNED_WITH_MIL',json.dumps(alignment),flush=True)


def train(out):
    prepare(out)
    with np.load(out/'inference.npz') as z: key=z['key_fit'].copy();value=z['values'].copy()
    with np.load(out/'training.npz') as z:
        qfit=z['query_fit'].copy();qtune=z['query_tune'].copy();coef=z['coefficient'].copy()
        truth=z['tune_truth'].copy();shift=z['tune_shift'].copy()
    device=torch.device('cuda'); t=lambda x:torch.tensor(x,device=device)
    k,q,qt,c,v,yt,st=map(t,(key,qfit,qtune,coef,value,truth,shift))
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    cn=F.normalize(c-c.mean(1,keepdim=True),dim=1);u=cn@cn.T;u.fill_diagonal_(-1e9)
    top=torch.topk(u,k=len(c)-1,dim=1)
    target=torch.zeros_like(u).scatter(1,top.indices,F.softmax(top.values/.043,dim=1)).detach()
    records=[]
    for seed in SEEDS:
        configure_reproducible_torch(seed,device,fast_cuda=True)
        model=HopfieldEncoder(192,384,128).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-3,fused=True)
        best=None;selected=None;history=[]
        for epoch in range(1,91):
            model.train();optimizer.zero_grad(set_to_none=True)
            ke=model(k);qe=model(q);logits=qe@ke.T/.041;logits.fill_diagonal_(-1e9)
            loss=F.kl_div(F.log_softmax(logits,dim=1),target,reduction='batchmean')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            if not torch.isfinite(loss) or not torch.isfinite(norm): raise ValueError('Nonfinite training')
            optimizer.step()
            if epoch==1 or epoch%10==0:
                model.eval()
                with torch.no_grad():
                    sim=model(qt)@model(k).T
                    candidates=[{'epoch':epoch,'topk':nk,'regime':r[0],
                        'tune_pd':float(corr(weights(sim,{'topk':nk,'regime':r[0]})@v+st,yt).mean().cpu())}
                        for nk in TOPKS for r in REGIMES]
                found=max(candidates,key=lambda x:x['tune_pd'])
                history.append({'epoch':epoch,'loss':float(loss.detach().cpu()),'best':found})
                if best is None or found['tune_pd']>best['tune_pd']:
                    best=found;selected={n:a.detach().cpu().clone() for n,a in model.state_dict().items()}
        torch.save({'state_dict':selected,'policy':best,'seed':seed},out/f'encoder_{seed}.pt')
        records.append({'seed':seed,'policy':best});write(out/f'history_{seed}.json',history)
        print('ASYMMETRIC_TUNE',json.dumps(records[-1]),flush=True)
    for p in (Path(__file__),Path(inspect.getfile(HopfieldEncoder)),Path(inspect.getfile(views))):
        dst=out/'code'/p.name;dst.parent.mkdir(exist_ok=True);shutil.copy2(p,dst)
    freeze={'schema':'rico.asymmetric-clean-step1500.v2','status':'FROZEN_BEFORE_HOLD',
        'canonical_seed':123457,'replication_seeds':list(SEEDS),'models':records,
        'source_commit':os.environ.get('GITHUB_SHA'),'run_id':os.environ.get('GITHUB_RUN_ID'),
        'architecture':'one shared 192->384->384->128 encoder; Q=[0,0,F64], K=[0,observed FIT Response64,F64]',
        'retrieval':'full FIT bank; TUNE topk/temperature; matched gene-value readout plus predicted shift',
        'excluded':['MIL teacher/student weights','PPI score bonus','value head','Step03 residual','dual space','SNR','query response'],
        'training':{'updates':90,'loss':'FIT coefficient-neighborhood KL','temperature':.041,'teacher_temperature':.043,
                    'self_excluded':True,'lr':.0002,'weight_decay':.001,'clip':5.,'fast_cuda':True},
        'response_coordinates':'historical Hopfield control_coefficients_fit -> float32 uncentered FIT SVD64; no rotation',
        'upstream_alignment':json.loads((out/'alignment.json').read_text()),
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,
                       'device':torch.cuda.get_device_name(0),'cublas':os.environ.get('CUBLAS_WORKSPACE_CONFIG')},
        'artifact_sha256':manifest_files(out)}
    write(out/'frozen.json',freeze)
    # All three prediction files are saved BEFORE opening HOLD truth.
    with np.load(out/'queries.npz') as z:
        for seed in SEEDS:
            model=FrozenAsymmetricHopfield(out,seed,'cuda')
            predictions={s:model.predict(z['family_'+s],z['control_'+s]) for s in ('tune','hold')}
            np.savez_compressed(out/f'predictions_{seed}.npz',**predictions)
    write(out/'predictions_frozen.json',{'freeze_sha256':file_sha(out/'frozen.json'),
        'predictions':{str(seed):file_sha(out/f'predictions_{seed}.npz') for seed in SEEDS}})
    score=json.loads((out/'shift_contract.json').read_text())
    with np.load(score['scoring_path']) as z:
        hold_truth=z['global_delta_hold'].copy()
    rows=[]
    for record in records:
        seed=record['seed']
        with np.load(out/f'predictions_{seed}.npz') as z:
            ts=numpy_corr(z['tune'],truth);hs=numpy_corr(z['hold'],hold_truth)
        if abs(ts.mean()-record['policy']['tune_pd'])>1e-6: raise ValueError('TUNE inference mismatch')
        np.savez_compressed(out/f'scores_{seed}.npz',tune=ts,hold=hs)
        rows.append({'seed':seed,'tune_pd':float(ts.mean()),'hold_pd':float(hs.mean()),'policy':record['policy']})
    summary={'status':'SCORED_FROZEN','run_id':freeze['run_id'],'source_commit':freeze['source_commit'],
        'canonical_seed':123457,'canonical_hold_pd':rows[0]['hold_pd'],'mean_hold_pd':float(np.mean([r['hold_pd'] for r in rows])),
        'mean_tune_pd':float(np.mean([r['tune_pd'] for r in rows])),'models':rows,
        'qualification':'User-directed clean-stack freeze; TUNE-only checkpoint/policy selection; developmental HOLD',
        'alignment':freeze['upstream_alignment'],'freeze_sha256':file_sha(out/'frozen.json')}
    write(out/'summary.json',summary);print('ASYMMETRIC_CLEAN_HOLD',json.dumps(summary),flush=True)


def verify(out):
    summary=json.loads((out/'summary.json').read_text())
    for n,item in summary['alignment']['sources'].items():
        if file_sha(Path(item['path']))!=item['sha256']:raise ValueError('Shared MIL drift: '+n)
    with np.load(out/'queries.npz') as z,np.load(out/'shared_mil/family64.npz') as f:
        for s,key in (('fit','fit'),('tune','tune'),('hold','hold_proxy')):
            np.testing.assert_array_equal(z['family_'+s],f['family64_'+key])
    score=json.loads((out/'shift_contract.json').read_text())
    if file_sha(Path(score['scoring_path']))!=score['scoring_sha256']:raise ValueError('Scoring source drift')
    with np.load(score['scoring_path']) as truth,np.load(out/'queries.npz') as queries:
        for seed in SEEDS:
            configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
            model=FrozenAsymmetricHopfield(out,seed,'cuda')
            with np.load(out/f'predictions_{seed}.npz') as saved,np.load(out/f'scores_{seed}.npz') as scores:
                for split in ('tune','hold'):
                    pred=model.predict(queries['family_'+split],queries['control_'+split])
                    np.testing.assert_array_equal(pred,saved[split])
                    np.testing.assert_allclose(numpy_corr(pred,truth['global_delta_'+split]),scores[split],atol=1e-12,rtol=0)
    write(out/'verified.json',{'status':'VERIFIED','summary_sha256':file_sha(out/'summary.json'),
        'same_MIL_control_Family64_ctrl19_response_bundle':True,'shared_Family64_values_exact':True,
        'all_six_prediction_matrices_exact':True,'independent_numpy_correlations':True})
    print('ASYMMETRIC_CLEAN_VERIFIED',(out/'verified.json').read_text(),flush=True)


def publish(out):
    from viper._cloud import ViperCloudDestination, manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    receipt=json.loads((out/'verified.json').read_text())
    if receipt['summary_sha256']!=file_sha(out/'summary.json'):raise ValueError('Verified summary drift')
    prefix='models/asymmetric_clean_step1500/'+str(json.loads((out/'summary.json').read_text())['run_id'])+'/'
    provider=GcsProvider(out,'mantra-mlfg-prod-uscentral1-8e7a');items=[];sources={}
    for rel,digest in manifest_files(out).items():
        p=out/rel;item=SnapshotFileRef(path=prefix+rel,sha256=digest,bytes=p.stat().st_size)
        items.append(item);sources[item.path]=p
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),
        revision=manifest_revision(tuple(items)),sources=sources,files=tuple(items))
    for item in items:provider.verify_file(provider.file_ref(snapshot,item.path),item)
    record={'snapshot':snapshot.model_dump(mode='json'),'model_prefix':prefix,'file_count':len(items),
            'all_cloud_files_verified':True,'native_viper_stage_execution':False,'status':'FROZEN_AND_PINNED'}
    write(out/'cloud_snapshot.ref.json',record);print('ASYMMETRIC_CLEAN_PINNED',json.dumps(record),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('train','verify','publish'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    {'train':train,'verify':verify,'publish':publish}[a.phase](a.output)

if __name__=='__main__':main()
