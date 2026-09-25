"""Archive and replay the historical raw asymmetric winner. Never train or select."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import numpy as np
import torch
import yaml
from rico.domain.asymmetric_hopfield import FrozenAsymmetricHopfield, file_sha, views
from rico.domain.hopfield.model import configure_reproducible_torch

EXP = Path('/home/machina/rico-controlstate-stopping-experiment')
PARENT = EXP/'asymmetric_family64_hold_frozen/36086388239'
SEEDS = (123457, 123458, 123459)

def read(p): return json.loads(Path(p).read_text())
def write(p, x):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(x, indent=2, sort_keys=True, allow_nan=False)+'\n')
def state_sha(state):
    h=hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode()); h.update(state[name].detach().cpu().numpy().tobytes())
    return h.hexdigest()
def copy_checked(src, dst, digest=None):
    src,dst=Path(src),Path(dst)
    expected=digest or file_sha(src)
    if file_sha(src)!=expected: raise ValueError('Source changed: '+str(src))
    dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src,dst)
    if file_sha(dst)!=expected: raise ValueError('Copy changed: '+str(dst))
    return expected

def export(out):
    out.mkdir(parents=True, exist_ok=False)
    parent=read(PARENT/'freeze.json'); parent_verified=read(PARENT/'verified_receipt.json')
    if file_sha(PARENT/'freeze.json')!='8d00873621962dd94d29c0b0d866a72030cacdf52fffdf9aebcc0a6c1a062b98':
        raise ValueError('Unexpected historical freeze')
    if file_sha(PARENT/'summary.json')!=parent_verified['summary_sha256'] or parent_verified['status']!='verified':
        raise ValueError('Historical score not verified')
    pm=read(PARENT/'prediction_manifest.json')
    if file_sha(PARENT/'prediction_manifest.json')!='88b0896cc754698a5b487a4371d59c8fc809d77a5b31b33bd99370ac711b3abc':
        raise ValueError('Historical prediction receipt changed')
    sources={}
    for name,r in parent['inputs'].items():
        dst=out/'sources'/(name+Path(r['path']).suffix)
        copy_checked(r['path'],dst,r['sha256'])
        sources[name]={**r,'capsule_path':str(dst.relative_to(out)),'bytes':dst.stat().st_size}
    for filename in ('freeze.json','summary.json','verified_receipt.json','prediction_manifest.json'):
        copy_checked(PARENT/filename,out/'lineage'/filename)
    copy_checked(PARENT/'inference_inputs.npz',out/'lineage/inference_inputs.npz',pm['outputs']['inference_inputs.npz'])
    root=Path(parent['inputs']['family']['path']).parent
    for filename in ('cluster64.json','ctrl19_holdout.json','response_target_bundle.json'):
        copy_checked(root/filename,out/'lineage'/filename)
    records=sorted((r for r in parent['records'] if r['name']=='original_asymmetric'),key=lambda r:r['seed'])
    if tuple(r['seed'] for r in records)!=SEEDS: raise ValueError('Wrong replication seeds')
    for r in records:
        seed=r['seed']; dst=out/'original_checkpoints'/f'{seed}.pt'
        copy_checked(r['path'],dst,r['sha256'])
        saved=torch.load(dst,map_location='cpu',weights_only=False)
        if state_sha(saved['state_dict'])!=r['state_sha256'] or saved['best']!=r['policy']:
            raise ValueError('Historical state/policy changed')
        torch.save({'state_dict':saved['state_dict'],'policy':r['policy'],'seed':seed},out/f'encoder_{seed}.pt')
        reloaded=torch.load(out/f'encoder_{seed}.pt',map_location='cpu',weights_only=True)
        if state_sha(reloaded['state_dict'])!=r['state_sha256']: raise ValueError('Export changed weights')
        if seed==123457:
            initial=torch.load(out/'sources/source_checkpoint.pt',map_location='cpu',weights_only=False)
            if state_sha(initial['state_dict'])!=r['state_sha256']: raise ValueError('Not original canonical checkpoint')
        for name in ('original_asymmetric_prediction.npz','original_asymmetric_hold_scores.npz'):
            rel=f'{seed}/{name}'; digest=parent_verified['outputs'][rel]
            copy_checked(PARENT/rel,out/'reference'/rel,digest)
        copy_checked(r['tune_scores_path'],out/'reference'/str(seed)/'tune_scores.npz',r['tune_scores_sha256'])
    with np.load(out/'sources/family.npz') as z:
        fam={s:z['family64_'+key].copy() for s,key in [('fit','fit'),('tune','tune'),('hold','hold_proxy')]}
        ids={s:z['hgnc_ids_'+key].astype(str) for s,key in [('fit','fit'),('tune','tune'),('hold','hold_proxy')]}
        perts={s:z['perts_'+key].astype(str) for s,key in [('fit','fit'),('tune','tune'),('hold','hold_proxy')]}
    mean=fam['fit'].mean(0,keepdims=True);std=fam['fit'].std(0,keepdims=True)
    scale=np.where(std>1e-6,std,1.0)
    f={s:(1.4*(x-mean)/scale).astype(np.float32) for s,x in fam.items()}
    with np.load(out/'lineage/inference_inputs.npz') as z:
        for s in fam: np.testing.assert_array_equal(f[s],z['original_'+s])
        expected_shift=z['hold_shift'].copy()
    with np.load(out/'sources/raw_descriptor.npz') as z:
        response=z['feature_fit'][:,64:128].copy()
        np.testing.assert_array_equal(z['perts_fit'].astype(str),perts['fit'])
    with np.load(out/'sources/target.npz') as z:
        values=z['matched_delta_fit'].copy();shift_fit=z['gene_shift_fit'].copy();genes=z['response_gene_ids'].copy()
        for s in fam: np.testing.assert_array_equal(z['perts_'+s].astype(str),perts[s])
    with np.load(out/'sources/control.npz') as z:
        control_fit=z['ctrl19_fit'].copy()
        controls={s:(z['cluster_probability_'+s]@z['cluster_decoder']).astype(np.float32) for s in fam}
        for s in fam: np.testing.assert_array_equal(z['perts_'+s].astype(str),perts[s])
    xa=np.concatenate((control_fit.astype(np.float64),np.ones((len(control_fit),1))),1)
    reg=.1*np.eye(xa.shape[1]);reg[-1,-1]=0.
    beta=np.linalg.solve(xa.T@xa+reg,xa.T@shift_fit.astype(np.float64))
    predicted=(np.concatenate((controls['hold'].astype(np.float64),np.ones((len(controls['hold']),1))),1)@beta).astype(np.float32)
    np.testing.assert_array_equal(predicted,expected_shift)
    keys=views(torch.from_numpy(f['fit']),torch.from_numpy(response)).numpy()
    np.savez_compressed(out/'inference.npz',family_mean=mean,family_scale=scale,shift_beta=beta,
                        key_fit=keys,values=values,gene_ids=genes,fit_ids=ids['fit'])
    np.savez_compressed(out/'queries.npz',**{'family_'+s:v for s,v in fam.items()},
                        **{'control_'+s:v for s,v in controls.items()},**{'perts_'+s:v for s,v in perts.items()})
    subprocess.run(['git','archive','--format=tar.gz','--output='+str(out/'source_code.tar.gz'),'HEAD',
                    'src','tools/freeze_asymmetric_winner.py','pyproject.toml','.github/workflows/pin-asymmetric-winner.yml'],check=True)
    subprocess.run(['git','-C','historical-code','archive','--format=tar.gz','--output='+str(out/'historical_source_code.tar.gz'),
                    'HEAD','src','.github/workflows'],check=True)
    lock={'schema':'rico.asymmetric-winner.sources.v1','sources':sources,
          'original_model_commit':'eb529e1f417c624309a1c8c820838e27fcec9244','checkpoint_reproduction_run':36084977206,
          'verified_HOLD_run':36086388239,'historical_implementation_commit':'f7203a6ed6967f9595b3d609e9ef7d3a991d2b49',
          'response_key_source':'Saved original FIT descriptor; float32 SVD of control_coefficients_fit; no new projection',
          'KL_training_target_source':'coefficient_targets_fit (NOT the key field)',
          'family_normalization':'FIT mean; std <= 1e-6 replaced by 1; multiply by 1.4; all split descriptors match exactly',
          'shift':'Original fixed penalty 0.1 analytic ridge materialized from FIT; saved HOLD shift reproduced exactly; no search',
          'data_status':'Historical prior bytes retained, including legacy GRN diffusion defects; not the cleaned MIL Family64',
          'MIL_modified':False,'optimizer_updates':0,'new_hyperparameter_selections':0,'seed_changed':False,
          'restoration_choice':'User-directed return to original raw asymmetric reference after lower-scoring clean-input rebuilds; not an independent test-set selection',
          'HOLD_status':'Repeatedly inspected developmental benchmark',
          'environment':{'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__)},
          'packaging_commit':os.environ['GITHUB_SHA'],'packaging_run':os.environ['GITHUB_RUN_ID']}
    (out/'source_lock.yaml').write_text(yaml.safe_dump(lock,sort_keys=True));write(out/'source_lock.json',lock)
    runtime=['inference.npz']+[f'encoder_{s}.pt' for s in SEEDS]
    freeze={'schema':'rico.asymmetric-historical-winner.v1','status':'FROZEN_EXISTING_WEIGHTS',
            'canonical_seed':123457,'models':records,'original_metrics':read(PARENT/'summary.json')['aggregate'][0],
            'architecture':'Shared 192->384->384->128; Q=[0,0,F], K=[0,observed FIT R,F]',
            'no_retraining':True,'source_lock_sha256':file_sha(out/'source_lock.yaml'),
            'artifact_sha256':{r:file_sha(out/r) for r in runtime}}
    write(out/'frozen.json',freeze)
    print('EXPORTED_EXISTING_WINNER',json.dumps({'seeds':SEEDS,'canonical_policy':records[0]['policy'],'optimizer_updates':0}),flush=True)

def verify(out):
    frozen=read(out/'frozen.json');lock=read(out/'source_lock.json');rows=[]
    for name,r in lock['sources'].items():
        if file_sha(out/r['capsule_path'])!=r['sha256']: raise ValueError('Source capsule drift: '+name)
    with np.load(out/'queries.npz') as q,np.load(out/'sources/scoring.npz') as truth:
        for s in ('tune','hold'): np.testing.assert_array_equal(q['perts_'+s],truth['perts_'+s].astype(str))
        for r in frozen['models']:
            seed=r['seed'];configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
            model=FrozenAsymmetricHopfield(out,seed,'cuda');scores={};preds={}
            if state_sha(model.model.state_dict())!=r['state_sha256']:raise ValueError('Runtime weights changed')
            np.testing.assert_array_equal(model.gene_ids,truth['response_gene_ids'])
            for split in ('tune','hold'):
                pred=model.predict(q['family_'+split],q['control_'+split]);preds[split]=pred
                a=torch.tensor(pred,device='cuda');b=torch.tensor(truth['global_delta_'+split],device='cuda')
                a=a-a.mean(1,keepdim=True);b=b-b.mean(1,keepdim=True)
                rs=((a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-8)).cpu().numpy()
                aa=pred.astype(np.float64);bb=truth['global_delta_'+split].astype(np.float64)
                aa-=aa.mean(1,keepdims=True);bb-=bb.mean(1,keepdims=True)
                independent=(aa*bb).sum(1)/np.maximum(np.linalg.norm(aa,axis=1)*np.linalg.norm(bb,axis=1),1e-8)
                np.testing.assert_allclose(rs,independent,atol=5e-7,rtol=0)
                name='original_asymmetric_hold_scores.npz' if split=='hold' else 'tune_scores.npz'
                with np.load(out/'reference'/str(seed)/name) as saved:
                    np.testing.assert_allclose(rs,saved['scores'],atol=1e-7,rtol=0)
                scores[split]=float(rs.mean());scores[split+'_numpy64']=float(independent.mean())
            with np.load(out/'reference'/str(seed)/'original_asymmetric_prediction.npz') as ref:
                np.testing.assert_array_equal(preds['hold'],ref['prediction'])
            np.savez_compressed(out/f'predictions_{seed}.npz',**preds)
            rows.append({'seed':seed,'policy':r['policy'],**scores})
    expected=frozen['original_metrics']
    np.testing.assert_equal(rows[0]['hold'],expected['canonical_hold'])
    np.testing.assert_equal(float(np.mean([r['hold'] for r in rows])),expected['mean_hold'])
    result={'status':'VERIFIED_FROZEN_WINNER','canonical_hold_pd':rows[0]['hold'],
            'canonical_tune_pd':rows[0]['tune'],'mean_hold_pd':float(np.mean([r['hold'] for r in rows])),
            'mean_tune_pd':float(np.mean([r['tune'] for r in rows])),'models':rows,
            'all_three_original_HOLD_prediction_matrices_bitwise_exact':True,
            'all_original_weights_and_policies_exact':True,'independent_numpy_scores':True,
            'optimizer_updates':0,'new_hyperparameter_selections':0,'family_all_splits_exact':True,
            'original_HOLD_shift_exact':True,'canonical_seed_unchanged':True,'MIL_modified':False,
            'capsule_export_run':lock['packaging_run'],'source_lock_sha256':file_sha(out/'source_lock.yaml')}
    write(out/'verified.json',result)
    manifest={str(p.relative_to(out)):file_sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.suffix!='.log' and p.name not in ('manifest.json','cloud_snapshot.ref.json')}
    write(out/'manifest.json',manifest)
    print('WINNER_VERIFIED',json.dumps(result),flush=True)

def publish(out):
    from viper._cloud import ViperCloudDestination,manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    result=read(out/'verified.json')
    if result['status']!='VERIFIED_FROZEN_WINNER': raise ValueError('Verification incomplete')
    manifest=read(out/'manifest.json');manifest['manifest.json']=file_sha(out/'manifest.json')
    prefix='models/asymmetric_hopfield_winner/'+str(result['capsule_export_run'])+'/'
    provider=GcsProvider(out,'mantra-mlfg-prod-uscentral1-8e7a');items=[];sources={}
    for rel,digest in manifest.items():
        path=out/rel
        if file_sha(path)!=digest:raise ValueError('File changed after verification: '+rel)
        item=SnapshotFileRef(path=prefix+rel,sha256=digest,bytes=path.stat().st_size)
        items.append(item);sources[item.path]=path
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),
                                      revision=manifest_revision(tuple(items)),sources=sources,files=tuple(items))
    for item in items:provider.verify_file(provider.file_ref(snapshot,item.path),item)
    ref={'status':'FROZEN_AND_PINNED','snapshot':snapshot.model_dump(mode='json'),'model_prefix':prefix,
         'all_cloud_files_verified':True,'file_count':len(items),'native_viper_stage_execution':False,
         'verified_receipt_sha256':file_sha(out/'verified.json'),'manifest_sha256':file_sha(out/'manifest.json')}
    write(out/'cloud_snapshot.ref.json',ref);print('WINNER_PINNED',json.dumps(ref),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('export','verify','publish'))
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    {'export':export,'verify':verify,'publish':publish}[args.phase](args.output)
