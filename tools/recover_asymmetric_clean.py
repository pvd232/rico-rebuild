"""Bounded clean-prior Hopfield calibration. FIT train, mean-TUNE select, HOLD report.

No upstream reconstruction, legacy data, MIL weights, or seed selection.
"""
from __future__ import annotations
import argparse, hashlib, inspect, json, os, platform, shutil, time
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.nn import functional as F
from rico.domain.asymmetric_hopfield import file_sha, TOPKS, REGIMES
from rico.domain.asymmetric_calibrated import REQUIRED, CalibratedAsymmetricHopfield, calibrated_weights, adapted
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch

EXP=Path('/home/machina/rico-controlstate-stopping-experiment')
SOURCE=EXP/'frozen_asymmetric_clean/36140377724'
SOURCE_FREEZE='0db23412188c5984f4a1ae56545327224803d4879e48769ba3dbffe6e2e0ce97'
SEEDS=(123457,123458,123459)
BASE=dict(updates=180,response_scale=1.,family_scale=1.,lr=.0002,wd=.001,train_tau=.041,target_tau=.043,
          target='coefficient',coeff_aux=0.,gene_aux=0.,family_bias=0.)
ARMS={
    'baseline90':{**BASE,'updates':90}, 'extended180':dict(BASE),
    **{f'response_x{s:g}':{**BASE,'response_scale':s} for s in (.25,.5,2.,4.)},
    **{f'family_x{s:g}':{**BASE,'family_scale':s} for s in (.5,2.)},
    **{f'lr_{s:g}':{**BASE,'lr':s} for s in (.0001,.0005,.001)},
    **{f'train_tau_{s:g}':{**BASE,'train_tau':s} for s in (.02,.08)},
    **{f'target_tau_{s:g}':{**BASE,'target_tau':s} for s in (.02,.08)},
    **{f'wd_{s:g}':{**BASE,'wd':s} for s in (.01,.1)},
    **{f'coeff_aux_{s:g}':{**BASE,'coeff_aux':s} for s in (.2,1.)},
    **{f'gene_aux_{s:g}':{**BASE,'gene_aux':s} for s in (.2,1.)},
    'gene_target':{**BASE,'target':'gene'}, 'mixed_target':{**BASE,'target':'mixed'},
    **{f'family_bias_{s:g}':{**BASE,'family_bias':s} for s in (.05,.15)},
}


def read(p):return json.loads(Path(p).read_text())
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n'
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(raw);tmp.replace(p)
def log(tag,row):print(tag,json.dumps(row,sort_keys=True,allow_nan=False),flush=True)
def corr(p,y):
    a=p-p.mean(1,keepdim=True);b=y-y.mean(1,keepdim=True)
    return (a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-8)
def corr64(p,y):
    a=np.asarray(p,np.float64);b=np.asarray(y,np.float64)
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-12)
def hashes(root):return {str(p.relative_to(root)):file_sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.suffix!='.log'}


def prepare(out):
    if file_sha(SOURCE/'frozen.json')!=SOURCE_FREEZE:raise ValueError('Source freeze drift')
    source=read(SOURCE/'frozen.json');alignment=read(SOURCE/'alignment.json')
    for rel,digest in source['artifact_sha256'].items():
        if file_sha(SOURCE/rel)!=digest:raise ValueError('Input drift: '+rel)
    for k,digest in REQUIRED.items():
        if alignment['sources'][k]['sha256']!=digest or file_sha(Path(alignment['sources'][k]['path']))!=digest:
            raise ValueError('Clean MIL source mismatch: '+k)
    graph=alignment['clean_priors']
    for k in ('ppi','grn'):
        if file_sha(Path(graph[k+'_source']))!=graph[k+'_sha256']:raise ValueError('Prior drift: '+k)
    out.mkdir(parents=True,exist_ok=False)
    for name in ('inference.npz','queries.npz','training.npz','alignment.json','shift_contract.json'):
        shutil.copy2(SOURCE/name,out/name)
    shutil.copytree(SOURCE/'shared_mil',out/'shared_mil')
    original=out/'source';original.mkdir()
    for name in ('frozen.json','source_lock.yaml','summary.json','verified.json','cloud_snapshot.ref.json','response_key_restoration.json'):
        shutil.copy2(SOURCE/name,original/name)
    for p in (Path(__file__),Path(inspect.getfile(HopfieldEncoder)),Path(inspect.getfile(CalibratedAsymmetricHopfield))):
        (out/'code').mkdir(exist_ok=True);shutil.copy2(p,out/'code'/p.name)
    spec={'schema':'rico.clean-asymmetric-calibration.spec.v1','source_capsule':str(SOURCE),'source_freeze_sha256':SOURCE_FREEZE,
          'source_cloud':read(SOURCE/'cloud_snapshot.ref.json'),'alignment':alignment,'arms':ARMS,'seeds':list(SEEDS),
          'fits':len(ARMS)*len(SEEDS),'selection':'each checkpoint/policy on TUNE; configuration by mean TUNE over the three fixed seeds',
          'canonical_seed':123457,'all_HOLD_scored_after_complete_TUNE_ranking':True,
          'data_changes':False,'MIL_changes':False,'legacy_inputs':False,'corrections_or_value_heads':False,
          'response_key':'unchanged historical control_coefficients_fit SVD64; cached, not recomputed',
          'independent_variable_scope':'Hopfield adapter relative scales, optimization, supervision and optional same-Family64 similarity bias',
          'same_90_epoch_and_180_epoch_evaluation_cadence':10,'topks':list(TOPKS),'regimes':list(REGIMES),
          'HOLD_qualification':'repeated developmental benchmark; not an untouched test',
          'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA'),
          'environment':{'python':platform.python_version(),'torch':str(torch.__version__),'numpy':str(np.__version__),
                         'cuda':str(torch.version.cuda),'device':torch.cuda.get_device_name(0),'fast_cuda':True},
          'source_files':hashes(original)}
    write(out/'experiment_spec.json',spec)
    (out/'experiment_spec.yaml').write_text(yaml.safe_dump(spec,sort_keys=True))
    return spec


def load(out):
    with np.load(out/'inference.npz',allow_pickle=False) as z:k=z['key_fit'].copy();v=z['values'].copy()
    with np.load(out/'training.npz',allow_pickle=False) as z:
        q=z['query_fit'].copy();qt=z['query_tune'].copy();c=z['coefficient'].copy();yt=z['tune_truth'].copy();st=z['tune_shift'].copy()
    return [torch.tensor(x,device='cuda') for x in (k,q,qt,c,v,yt,st)]


def distribution(x,tau):
    n=F.normalize(x-x.mean(1,keepdim=True),dim=1);u=n@n.T;u.fill_diagonal_(-1e9)
    top=torch.topk(u,k=len(x)-1,dim=1)
    result=torch.zeros_like(u).scatter(1,top.indices,F.softmax(top.values/tau,dim=1)).detach()
    if torch.count_nonzero(result.diag()) or not torch.allclose(result.sum(1),torch.ones(len(x),device=x.device),atol=1e-6):
        raise ValueError('Teacher self-exclusion/normalization failed')
    return result


def train_one(out,name,cfg,seed,data,targets):
    k,q,qt,c,v,yt,st=data
    configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
    model=HopfieldEncoder(192,384,128).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'],fused=True)
    ka,qa,qta=[adapted(a,cfg) for a in (k,q,qt)]
    if torch.count_nonzero(qa[:,:128]) or torch.count_nonzero(qta[:,:128]):raise ValueError('Privileged query block')
    bias=cfg['family_bias']; bf=bt=None
    if bias:
        fk=F.normalize(k[:,128:],dim=1)
        bf=bias*(F.normalize(q[:,128:],dim=1)@fk.T);bt=bias*(F.normalize(qt[:,128:],dim=1)@fk.T)
    target=targets[(cfg['target'],cfg['target_tau'])]
    best=None;state=None;hist=[];start=time.time()
    for epoch in range(1,cfg['updates']+1):
        model.train();optimizer.zero_grad(set_to_none=True)
        ke=model(ka);qe=model(qa);sim=qe@ke.T
        logits=(sim if bf is None else sim+bf)/cfg['train_tau'];logits.fill_diagonal_(-1e9)
        lp=F.log_softmax(logits,dim=1);kl=F.kl_div(lp,target,reduction='batchmean');loss=kl
        if cfg['coeff_aux'] or cfg['gene_aux']:
            w=lp.exp()
            if cfg['coeff_aux']:loss=loss+cfg['coeff_aux']*(1-corr(w@c,c).mean())
            if cfg['gene_aux']:loss=loss+cfg['gene_aux']*(1-corr(w@v,v).mean())
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):raise ValueError('Nonfinite optimizer')
        optimizer.step()
        if epoch==1 or epoch%10==0:
            model.eval()
            with torch.no_grad():
                similarity=model(qta)@model(ka).T
                candidates=[]
                for nk in TOPKS:
                    for reg in REGIMES:
                        pol={'epoch':epoch,'topk':nk,'regime':reg[0]}
                        pred=calibrated_weights(similarity,pol,bt)@v+st
                        candidates.append({**pol,'tune_pd':float(corr(pred,yt).mean().cpu())})
            found=max(candidates,key=lambda z:z['tune_pd'])
            hist.append({'epoch':epoch,'loss':float(loss.detach().cpu()),'kl':float(kl.detach().cpu()),'best':found})
            if best is None or found['tune_pd']>best['tune_pd']:
                best=found;state={n:a.detach().cpu().clone() for n,a in model.state_dict().items()}
    parity=None
    if name=='baseline90':
        original=torch.load(SOURCE/f'encoder_{seed}.pt',map_location='cpu',weights_only=True)
        diff=max(float((state[n]-original['state_dict'][n]).abs().max()) for n in state)
        if diff!=0 or best!=original['policy']:raise ValueError(f'Clean baseline training parity failed: {seed} {diff} {best} {original["policy"]}')
        parity={'weights_exact':True,'policy_exact':True,'max_parameter_difference':diff}
    folder=out/'checkpoints'/name;folder.mkdir(parents=True,exist_ok=True)
    cp=folder/f'{seed}.pt';torch.save({'state_dict':state,'policy':best,'seed':seed,'config':cfg},cp)
    write(out/'histories'/name/f'{seed}.json',hist)
    row={'arm':name,'seed':seed,'policy':best,'tune_pd':best['tune_pd'],'elapsed_seconds':time.time()-start,
         'checkpoint_sha256':file_sha(cp),'baseline_parity':parity}
    log('CLEAN_RECOVERY_TUNE',row)
    return row


def run(out):
    spec=prepare(out);data=load(out);k,q,qt,c,v,yt,st=data
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    targets={}
    for source,tau in sorted({(a['target'],a['target_tau']) for a in ARMS.values()}):
        targets[(source,tau)]=(distribution(c,tau) if source=='coefficient' else distribution(v,tau) if source=='gene'
                               else .5*distribution(c,tau)+.5*distribution(v,tau))
    rows=[]
    for name,cfg in ARMS.items():
        for seed in SEEDS:
            rows.append(train_one(out,name,cfg,seed,data,targets));write(out/'partial_tune.json',rows)
    ranking=sorted([{'arm':name,'mean_tune_pd':float(np.mean([r['tune_pd'] for r in rows if r['arm']==name]))}
                    for name in ARMS],key=lambda r:r['mean_tune_pd'],reverse=True)
    selected=ranking[0]['arm']
    write(out/'tune_ranking.json',{'selected':selected,'ranking':ranking,'records':rows,'HOLD_response_arrays_read':0})
    freeze={'schema':'rico.clean-asymmetric-calibration.v1','status':'FROZEN_BEFORE_HOLD','selected_arm':selected,
            'canonical_seed':123457,'seeds':list(SEEDS),'arms':ARMS,'alignment':spec['alignment'],
            'source_capsule_sha256':SOURCE_FREEZE,'run_id':spec['run_id'],'commit':spec['commit'],
            'selection':'mean TUNE across fixed seeds; no HOLD used','artifact_sha256':hashes(out)}
    write(out/'frozen.json',freeze);log('CLEAN_RECOVERY_FROZEN',{'selected':selected,'ranking':ranking})
    with np.load(out/'queries.npz',allow_pickle=False) as z:
        queries={s:(z['family_'+s].copy(),z['control_'+s].copy()) for s in ('tune','hold')}
    # Runtime loader verifies the frozen hashes; reproduce selected models first, all other arms likewise.
    manifests={};tune_truth=yt.cpu().numpy()
    for name in ARMS:
        for seed in SEEDS:
            model=CalibratedAsymmetricHopfield(out,name,seed,'cuda')
            predictions={s:model.predict(*queries[s]) for s in queries}
            ref=next(r for r in rows if r['arm']==name and r['seed']==seed)
            if abs(float(corr64(predictions['tune'],tune_truth).mean())-ref['tune_pd'])>1e-6:raise ValueError('Inference/TUNE drift')
            if name=='baseline90':
                with np.load(SOURCE/f'predictions_{seed}.npz') as old:
                    for s in queries:np.testing.assert_array_equal(predictions[s],old[s])
            p=out/'predictions'/name/f'{seed}.npz';p.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(p,**predictions);manifests[str(p.relative_to(out))]=file_sha(p)
    write(out/'predictions_frozen.json',{'freeze_sha256':file_sha(out/'frozen.json'),'outputs':manifests,'HOLD_response_arrays_read':0})
    # Only now open HOLD truth. Selection above is immutable and already persisted.
    shift=read(out/'shift_contract.json')
    if file_sha(Path(shift['scoring_path']))!=shift['scoring_sha256']:raise ValueError('Truth source drift')
    with np.load(shift['scoring_path'],allow_pickle=False) as z:hold_truth=z['global_delta_hold'].copy()
    results=[]
    for row in rows:
        with np.load(out/'predictions'/row['arm']/f'{row["seed"]}.npz') as z:
            ts=corr64(z['tune'],tune_truth);hs=corr64(z['hold'],hold_truth)
        p=out/'scores'/row['arm']/f'{row["seed"]}.npz';p.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(p,tune=ts,hold=hs)
        results.append({**row,'tune_pd':float(ts.mean()),'hold_pd':float(hs.mean())})
    aggregate=[]
    for item in ranking:
        sub=[r for r in results if r['arm']==item['arm']]
        aggregate.append({**item,'canonical_hold_pd':sub[0]['hold_pd'],'mean_hold_pd':float(np.mean([r['hold_pd'] for r in sub])),
                          'per_seed_hold':[r['hold_pd'] for r in sub]})
    summary={'run_id':spec['run_id'],'commit':spec['commit'],'selected_arm':selected,'selected':aggregate[0],
             'baseline':next(r for r in aggregate if r['arm']=='baseline90'),'aggregate':aggregate,'results':results,
             'source_prior_files_unchanged':True,'MIL_unchanged':True,'all_baselines_bitwise_exact':True,
             'selection_frozen_before_HOLD':True,'status':'SCORED','canonical_seed':123457}
    write(out/'summary.json',summary)
    table=['# Clean asymmetric Hopfield recovery','',f'Run {spec["run_id"]}. Selected on mean TUNE: `{selected}`.','',
           '| Arm | Mean TUNE | Canonical HOLD | Mean HOLD |','|---|---:|---:|---:|']
    table += [f'| {r["arm"]} | {r["mean_tune_pd"]:.9f} | {r["canonical_hold_pd"]:.9f} | {r["mean_hold_pd"]:.9f} |' for r in aggregate]
    (out/'REPORT.md').write_text('\n'.join(table)+'\n')
    log('CLEAN_RECOVERY_SUMMARY',{'selected':summary['selected'],'baseline':summary['baseline'],'fits':len(results)})


def verify(out):
    manifest=read(out/'frozen.json');summary=read(out/'summary.json');pm=read(out/'predictions_frozen.json')
    if pm['freeze_sha256']!=file_sha(out/'frozen.json'):raise ValueError('Selection freeze drift')
    for rel,digest in pm['outputs'].items():
        if file_sha(out/rel)!=digest:raise ValueError('Frozen predictions drift')
    scoring=read(out/'shift_contract.json')
    with np.load(scoring['scoring_path']) as z:truth={s:z['global_delta_'+s].copy() for s in ('tune','hold')}
    with np.load(out/'queries.npz') as z:queries={s:(z['family_'+s].copy(),z['control_'+s].copy()) for s in truth}
    for name in manifest['arms']:
        for seed in manifest['seeds']:
            model=CalibratedAsymmetricHopfield(out,name,seed,'cuda')
            with np.load(out/'predictions'/name/f'{seed}.npz') as old,np.load(out/'scores'/name/f'{seed}.npz') as scores:
                for split in truth:
                    pred=model.predict(*queries[split]);np.testing.assert_array_equal(pred,old[split])
                    np.testing.assert_allclose(corr64(pred,truth[split]),scores[split],atol=1e-12,rtol=0)
    for key,digest in REQUIRED.items():
        if file_sha(Path(manifest['alignment']['sources'][key]['path']))!=digest:raise ValueError('MIL drift')
    receipt={'status':'VERIFIED','summary_sha256':file_sha(out/'summary.json'),'all_prediction_matrices_exact':len(summary['results'])*2,
             'source_prior_files_unchanged':True,'MIL_unchanged':True,'baselines_weights_and_predictions_exact':True,
             'independent_numpy64_scoring':True,'selected':summary['selected']}
    write(out/'verified.json',receipt);log('CLEAN_RECOVERY_VERIFIED',receipt)


def publish(out):
    from viper._cloud import ViperCloudDestination,manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    if read(out/'verified.json')['summary_sha256']!=file_sha(out/'summary.json'):raise ValueError('Verification drift')
    prefix='models/asymmetric_clean_recovery/'+str(read(out/'summary.json')['run_id'])+'/'
    provider=GcsProvider(out,'mantra-mlfg-prod-uscentral1-8e7a');items=[];sources={}
    for rel,digest in hashes(out).items():
        p=out/rel;item=SnapshotFileRef(path=prefix+rel,sha256=digest,bytes=p.stat().st_size)
        items.append(item);sources[item.path]=p
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),
        revision=manifest_revision(tuple(items)),sources=sources,files=tuple(items))
    for item in items:provider.verify_file(provider.file_ref(snapshot,item.path),item)
    receipt={'snapshot':snapshot.model_dump(mode='json'),'model_prefix':prefix,'file_count':len(items),'all_cloud_files_verified':True,
             'native_viper_stage_execution':False,'status':'PINNED'}
    write(out/'cloud_snapshot.ref.json',receipt);log('CLEAN_RECOVERY_PINNED',receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('run','verify','publish'));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();{'run':run,'verify':verify,'publish':publish}[a.phase](a.output)
