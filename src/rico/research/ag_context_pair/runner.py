"""Bounded continuation experiment, with exact step-zero parity and TUNE selection.

No source or policy mutation to the ongoing scratch-initialized TxPert comparison.
All independent predictions are frozen before this experiment opens HOLD labels.
"""
import argparse, gc, json, os, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .model import CONFIGS, Config, Model
from rico.research.matched_identity.inputs import restore,graphs,FREEZE,DATA_SHA,SEEDS
from rico.research.matched_identity.runner import target_distribution,corr,corr64
from rico.research.architecture_sweep.io import read,write,sha,publish,log
from rico.domain.asymmetric_calibrated import calibrated_weights
from rico.domain.asymmetric_hopfield import TOPKS,REGIMES
from rico.domain.hopfield.model import configure_reproducible_torch as _configure

def configure_reproducible_torch(seed,device,fast_cuda=True):
    _configure(seed,device,fast_cuda=False)
    torch.use_deterministic_algorithms(True)

from .inputs import load, level, prepare_features

@torch.no_grad()
def select(model,p,step,fixed):
    model.eval();sim,_=model.similarity(p,'tune');rows=[]
    for k in TOPKS:
        for reg in REGIMES:
            pol={'epoch':step,'topk':k,'regime':reg[0]}
            pred=calibrated_weights(sim,pol)@p['fit_values']+p['tune_shift']
            rows.append({**pol,'tune_pd':float(corr(pred,p['tune_truth']).mean())})
    pred=calibrated_weights(sim,fixed)@p['fit_values']+p['tune_shift']
    return max(rows,key=lambda r:r['tune_pd']),float(corr(pred,p['tune_truth']).mean())

def train(root,p,target,cfg,seed):
    folder=root/'results'/cfg.name/str(seed);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'fit.json').exists():
        old=read(folder/'fit.json')
        if old['config']!=cfg.record():raise ValueError('Resume definition drift')
        if old.get('feature_lock_sha256')!=sha(root/'alphagenome/feature_lock.json'):raise ValueError('Feature resume drift')
        return old
    d=level(p,cfg);configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
    saved=torch.load(root/'incumbent/checkpoints/response_x0.25'/f'{seed}.pt',map_location='cpu',weights_only=True)
    model=Model(cfg,d,saved).cuda();model.eval();fixed=dict(saved['policy'])
    comparator=Model(Config('numeric_control',updates=0),d,saved).cuda().eval()
    legacy_errors={}
    with torch.no_grad(),np.load(root/'incumbent'/f'predictions_{seed}.npz') as old:
        for split in ('tune','hold'):
            actual=model.predict(d,split,fixed).cpu().numpy()
            expected=comparator.predict(d,split,fixed).cpu().numpy()
            np.testing.assert_array_equal(actual,expected)
            legacy_errors[split]=float(np.max(np.abs(actual-old[split])))
        _,delta=model.identity(d)
        if torch.count_nonzero(delta):raise ValueError('Not exactly function preserving')
    del comparator
    parity={'full_precision_initial_predictions_bitwise_exact':True,'initial_identity_change':0.0,
            'legacy_fast_cuda_prediction_errors':legacy_errors}
    start=time.monotonic();best,fixed_tune=select(model,d,0,fixed)
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    selected_fixed=fixed_tune;history=[{'step':0,'best':best,'fixed_policy_tune':fixed_tune}]
    params=[]
    if cfg.hop_lr:params.append({'params':model.hop.parameters(),'lr':cfg.hop_lr})
    if model.active:params.append({'params':[v for k,v in model.named_parameters() if not k.startswith('hop.')],'lr':cfg.identity_lr})
    optim=torch.optim.AdamW(params,weight_decay=.001,fused=True) if params else None
    gradient_record=None
    for step in range(1,cfg.updates+1):
        model.train();optim.zero_grad(set_to_none=True)
        sim,delta=model.similarity(d,'fit');logits=sim/.041;logits.fill_diagonal_(-1e9)
        kl=F.kl_div(F.log_softmax(logits,dim=1),target,reduction='batchmean')
        # This is a separately registered regularized continuation, NOT described
        # as the unchanged-loss scratch comparison. Penalty uses FIT rows only.
        penalty=delta[d['rows']['fit']].square().mean()/1.4**2
        loss=kl+cfg.penalty*penalty
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):raise ValueError('Nonfinite training')
        if step==2:
            gradient_record={k:float(v.grad.norm()) for k,v in model.named_parameters() if v.grad is not None}
        optim.step()
        if step==1 or step%10==0:
            pol,fs=select(model,d,step,fixed)
            history.append({'step':step,'KL':float(kl.detach()),'identity_penalty':float(penalty.detach()),'best':pol,'fixed_policy_tune':fs})
            if pol['tune_pd']>best['tune_pd']+1e-8:
                best=pol;selected_fixed=fs;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state);model.eval()
    torch.save({'config':cfg.record(),'state_dict':state,'seed':seed,'policy':best,'source_policy':fixed},folder/'checkpoint.pt')
    with torch.no_grad():
        preds={s:model.predict(d,s,best).cpu().numpy() for s in ('tune','hold')}
        z,delta=model.identity(d)
        fi=d['rows']['fit'];ti=d['rows']['tune'];hi=d['rows']['hold']
        drift={s:float(delta[ix].norm()/d['clean_identity'][ix].norm().clamp_min(1e-12)) for s,ix in [('fit',fi),('tune',ti),('hold',hi)]}
        np.savez_compressed(folder/'identity.npz',identity=z[torch.cat((fi,ti,hi))].cpu().numpy(),ids=np.concatenate([d['ids'][ix.cpu().numpy()] for ix in (fi,ti,hi)]))
    np.savez_compressed(folder/'predictions.npz',**preds)
    write(folder/'history.json',history);write(folder/'gradients.json',gradient_record)
    write(folder/'freeze.json',{'checkpoint_sha256':sha(folder/'checkpoint.pt'),'predictions_sha256':sha(folder/'predictions.npz'),'HOLD_truth_opened':False})
    row={'name':cfg.name,'config':cfg.record(),'seed':seed,'policy':best,'tune_pd':float(corr64(preds['tune'],d['tune_truth'].cpu().numpy()).mean()),'fixed_policy_tune':selected_fixed,
         'seconds':time.monotonic()-start,'parity':parity,'relative_identity_change':drift,'single_model':True,'no_ensemble':True,
         'feature_lock_sha256':sha(root/'alphagenome/feature_lock.json'),
         'parameters':sum(v.numel() for v in model.parameters()),'selected_updates':best['epoch'],'code_commit':os.environ.get('GITHUB_SHA')}
    write(folder/'fit.json',row);log('AG_PAIR_FIT',row)
    del model,optim,state,preds,z,delta,d;gc.collect();torch.cuda.empty_cache();return row

def run(root):
    restore(root);p=load(root);target=target_distribution(p)
    out=root/'results';out.mkdir(exist_ok=True)
    spec={'schema':'rico.ag-context-pair.v1','fits':len(CONFIGS)*3,'configs':[c.record() for c in CONFIGS],
       'canonical_seed':123457,'seeds':list(SEEDS),'source_freeze':FREEZE,'data_sha256':DATA_SHA,
       'method':'exact pretrained Hopfield plus zero-initialized residual IDENTITY; one donor readout',
       'difference_from_scratch':'warm start, optional frozen Hopfield and FIT-only identity drift penalty; not an isolated graph-versus-scratch causal estimate',
       'unchanged':'priors,teacher,train temperature,adaptive retrieval grid,donor values,response scale,predicted shift',
       'AlphaGenome':'same verified 1Mb-context bank in both arms; targets-only versus all covered context',
       'feature_contract':read(root/'alphagenome/feature_lock.json'),
       'numeric_operator':'full FP32 throughout, deterministic algorithms, ordered CSR reductions; same-profile incumbent control included',
       'selection':'mean TUNE; checkpoint zero is eligible; HOLD only after all model selections',
       'incumbent_modified':False,'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA')}
    write(out/'spec.json',spec)
    shutil.copy2(root/'incumbent/cloud_snapshot.ref.json',out/'incumbent_cloud.ref.json')
    shutil.copy2(root/'data/cloud_source.ref.json',out/'data_cloud.ref.json')
    shutil.copy2(root/'data/prepared_receipt.json',out/'data_receipt.json')
    shutil.copytree(root/'alphagenome',out/'alphagenome',dirs_exist_ok=True)
    code=out/'code';code.mkdir(exist_ok=True)
    for path in Path(__file__).parent.glob('*.py'):shutil.copy2(path,code/path.name)
    rows=[]
    for cfg in CONFIGS:
        for seed in SEEDS:
            rows.append(train(root,p,target,cfg,seed));write(out/'progress.json',rows)
    ranking=sorted([{'name':c.name,'mean_tune':float(np.mean([r['tune_pd'] for r in rows if r['name']==c.name]))} for c in CONFIGS],key=lambda r:r['mean_tune'],reverse=True)
    write(out/'selection_frozen.json',{'ranking':ranking,'HOLD_truth_opened':False,'no_seed_selection':True})
    scoring=read(root/'data/scoring_source.json')
    with np.load(scoring['scoring_path'],allow_pickle=False) as z:truth=z['global_delta_hold'].copy()
    records=[]
    for row in rows:
        folder=out/row['name']/str(row['seed'])
        with np.load(folder/'predictions.npz') as z:
            hp=corr64(z['hold'],truth);tp=corr64(z['tune'],p['tune_truth'].cpu().numpy())
        np.savez_compressed(folder/'scores.npz',hold=hp,tune=tp)
        records.append({**row,'hold_pd':float(hp.mean())})
    aggregate=[]
    for item in ranking:
        rs=[r for r in records if r['name']==item['name']]
        aggregate.append({**item,'canonical_hold':next(r['hold_pd'] for r in rs if r['seed']==123457),'mean_hold':float(np.mean([r['hold_pd'] for r in rs])),
                          'per_seed_hold':[r['hold_pd'] for r in rs],'selected_updates':[r['selected_updates'] for r in rs]})
    summary={'run_id':os.environ.get('GITHUB_RUN_ID'),'fits':len(records),'aggregate':aggregate,'records':records,'selected':aggregate[0],'new_default_promoted':False,'incumbent_modified':False}
    write(out/'summary.json',summary)
    lines=['# Function-preserving identity learning','','| Candidate | Mean TUNE | Canonical HOLD | Mean HOLD |','|---|---:|---:|---:|']
    lines += [f"| {r['name']} | {r['mean_tune']:.9f} | {r['canonical_hold']:.9f} | {r['mean_hold']:.9f} |" for r in aggregate]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n');log('AG_PAIR_SCORED',summary)

def verify(root):
    p=load(root);out=root/'results';summary=read(out/'summary.json');checks=[]
    scoring=read(root/'data/scoring_source.json')
    with np.load(scoring['scoring_path'],allow_pickle=False) as z:truth={s:z['global_delta_'+s].copy() for s in ('tune','hold')}
    for cfg in CONFIGS:
        d=level(p,cfg)
        for seed in SEEDS:
            folder=out/cfg.name/str(seed);f=read(folder/'freeze.json')
            assert sha(folder/'checkpoint.pt')==f['checkpoint_sha256']
            assert sha(folder/'predictions.npz')==f['predictions_sha256']
            configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
            saved=torch.load(root/'incumbent/checkpoints/response_x0.25'/f'{seed}.pt',map_location='cpu',weights_only=True)
            model=Model(cfg,d,saved).cuda();cp=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(cp['state_dict']);model.eval();errors={}
            with np.load(folder/'predictions.npz') as z,torch.no_grad():
                for split in ('tune','hold'):
                    pred=model.predict(d,split,cp['policy']).cpu().numpy()
                    np.testing.assert_array_equal(pred,z[split])
                    errors[split]=float(np.max(np.abs(pred-z[split])))
                    r=next(r for r in summary['records'] if r['name']==cfg.name and r['seed']==seed)
                    assert abs(float(corr64(z[split],truth[split]).mean())-r[split+'_pd'])<1e-10
            checks.append({'name':cfg.name,'seed':seed,'errors':errors})
            del model,cp;gc.collect();torch.cuda.empty_cache()
    write(out/'verified.json',{'fresh_process':True,'predictions_replayed':len(checks)*2,'summary_sha256':sha(out/'summary.json'),'records':checks})
    ref=publish(out,'experiments/alphagenome_context_pair/'+str(summary['run_id']))
    log('AG_PAIR_PINNED',{'fits':len(checks),'snapshot':ref['snapshot']})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=('run','verify'));ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--ag-export',type=Path)
    a=ap.parse_args()
    if os.environ.get('RUNNER_NAME')!='mantra-rico-l4':
        raise RuntimeError('Original L4 only; no fallback')
    if a.phase=='run':
        if a.ag_export is None:ap.error('--ag-export is required for training')
        prepare_features(a.root,a.ag_export)
    {'run':run,'verify':verify}[a.phase](a.root)
