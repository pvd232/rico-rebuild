"""Executed clean architecture campaign; no writes to the accepted model.

TUNE selects checkpoints/configurations. HOLD scoring follows saved prediction
hashes. Each scientific candidate is a single trainable network, not an ensemble.
"""
from __future__ import annotations
import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from . import data
from .io import read, write, sha, hashes, log, publish
from .model import Config, UpgradeModel, response_loss, row_correlation
from .configs import configurations, suite, specification, coupled_configurations, coupled_suite
from rico.domain.hopfield.model import configure_reproducible_torch


def corr64(a: np.ndarray,b: np.ndarray) -> np.ndarray:
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-12)


def diagnostics(pred: np.ndarray,truth: np.ndarray,tf: np.ndarray) -> tuple[dict,np.ndarray]:
    from scipy.stats import rankdata
    a=pred.astype(np.float64);b=truth.astype(np.float64);score=corr64(a,b)
    ac=a-a.mean(1,keepdims=True);bc=b-b.mean(1,keepdims=True)
    ac/=np.maximum(np.linalg.norm(ac,axis=1,keepdims=True),1e-12)
    bc/=np.maximum(np.linalg.norm(bc,axis=1,keepdims=True),1e-12)
    similarity=ac@bc.T;correct=np.diag(similarity)
    discrimination=((similarity<=correct[:,None]).sum(1)-1)/max(len(a)-1,1)
    true_top=np.argpartition(-np.abs(b),49,axis=1)[:,:50]
    pred_top=np.argpartition(-np.abs(a),49,axis=1)[:,:50]
    overlap=np.array([len(set(x)&set(y))/50 for x,y in zip(true_top,pred_top)])
    sign=np.take_along_axis(np.sign(a)==np.sign(b),true_top,axis=1).mean()
    result={'pearson_delta':float(score.mean()),'mse':float(np.mean((a-b)**2)),
        'spearman_delta':float(corr64(rankdata(a,axis=1),rankdata(b,axis=1)).mean()),
        'perturbation_discrimination':float(discrimination.mean()),
        'top50_effect_overlap':float(overlap.mean()),'top50_direction_match':float(sign),
        'top50_is_significance_test':False,
        'median_amplitude_ratio':float(np.median(np.linalg.norm(a,axis=1)/np.maximum(np.linalg.norm(b,axis=1),1e-12))),
        'tf_count':int(tf.sum()),'tf_pearson_delta':float(score[tf].mean()) if tf.any() else None,
        'non_tf_pearson_delta':float(score[~tf].mean()) if (~tf).any() else None,
        'mean_prediction_variance':float(np.mean(np.var(a,axis=0)))}
    return result,score


def transform(pack: dict,cfg: Config) -> dict:
    p=dict(pack)
    if cfg.sign_mode=='shuffle':
        index=np.random.default_rng(81173).permutation(len(p['edge_sign']))
        p['edge_sign']=p['edge_sign'][torch.as_tensor(index,device=p['edge_sign'].device)]
    names=p['relation_names']
    if cfg.relation_mode=='reverse':
        p['operators']=list(p['operators']);p['induced']=list(p['induced'])
        for i,name in enumerate(names):
            if name.startswith('reg_'):
                other=name.replace('_forward','_temp').replace('_reverse','_forward').replace('_temp','_reverse')
                j=names.index(other);p['operators'][i]=pack['operators'][j];p['induced'][i]=pack['induced'][j]
    elif cfg.relation_mode=='unsigned':
        p['operators']=list(p['operators']);p['induced']=list(p['induced'])
        for direction in ('forward','reverse'):
            indices=[i for i,n in enumerate(names) if n.startswith('reg_') and n.endswith(direction)]
            merged=sum((pack['operators'][i] for i in indices[1:]),pack['operators'][indices[0]]).coalesce()/len(indices)
            local=sum(pack['induced'][i] for i in indices)/len(indices)
            for i in indices:p['operators'][i]=merged;p['induced'][i]=local
    elif cfg.relation_mode=='rewire':
        # Conjugate every relation by the same deterministic node permutation.
        # Edge counts, weights, and degree multisets are preserved; named biology
        # is broken. The signed readout is deliberately unchanged in this control.
        perm=torch.as_tensor(np.random.default_rng(62921).permutation(len(p['ids'])),device=p['blocks'][0].device)
        p['operators']=[torch.sparse_coo_tensor(perm[a.coalesce().indices()],a.coalesce().values(),a.shape).coalesce() for a in pack['operators']]
    return p


def model_for(cfg: Config,p: dict) -> UpgradeModel:
    return UpgradeModel(cfg,[x.shape[1] for x in p['blocks']],p['relation_names'],
        len(p['regulator_ids']),p['edge_tf'],p['edge_gene'],p['edge_sign'],len(p['gene_ids'])).to(p['blocks'][0].device)


def forward(model,p,split,rows=None,mode=None):
    if rows is None:rows=p['rows'][split]
    if split=='fit':
        indices=p['fit_lookup'][rows]
        if (indices<0).any():raise ValueError('Training query is not FIT')
        control=p['controls']['fit'][indices]
    else:control=p['controls'][split]
    kw={}
    if model.cfg.head=='retrieval':
        kw={'bank_rows':p['rows']['fit'],'bank_values':p['fit_values'],'bank_response':p['fit_response']}
    return model(p,rows,control,selector_mode=mode,**kw)


def baseline(out: Path) -> dict:
    from rico.domain.asymmetric_hopfield import load_clean_asymmetric
    out.mkdir(parents=True,exist_ok=True);rows=[]
    scoring=read(data.INCUMBENT/'shift_contract.json')
    with np.load(scoring['scoring_path'],allow_pickle=False) as z:
        truth={s:z['global_delta_'+s].copy() for s in ('tune','hold')}
    with np.load(data.INCUMBENT/'queries.npz',allow_pickle=False) as z:
        queries={s:(z['family_'+s].copy(),z['control_'+s].copy()) for s in truth}
    for seed in data.SEEDS:
        model=load_clean_asymmetric(data.INCUMBENT,seed=seed,device='cuda')
        with np.load(data.INCUMBENT/f'predictions_{seed}.npz',allow_pickle=False) as saved:
            scores={}
            for split in truth:
                pred=model.predict(*queries[split]);np.testing.assert_array_equal(pred,saved[split])
                scores[split]=float(corr64(pred,truth[split]).mean())
        rows.append({'seed':seed,**scores});del model
    if abs(rows[0]['hold']-.5711695111111512)>1e-10:raise ValueError('Incumbent score did not reproduce')
    result={'status':'VERIFIED_UNCHANGED','frozen_sha256':data.INCUMBENT_SHA,
        'canonical_hold_pd':rows[0]['hold'],'mean_hold_pd':float(np.mean([x['hold'] for x in rows])),
        'canonical_tune_pd':rows[0]['tune'],'mean_tune_pd':float(np.mean([x['tune'] for x in rows])),
        'models':rows,'all_six_prediction_matrices_exact':True,'optimizer_updates':0}
    write(out/'result.json',result);log('INCUMBENT_REPLAY',result);torch.cuda.empty_cache();return result


def prepare(root: Path) -> None:
    root.mkdir(parents=True,exist_ok=True)
    spec=specification();spec.update({'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA')})
    write(root/'campaign_spec.json',spec)
    receipt=data.prepare(root/'data')
    dst=root/'data'/'implementation';dst.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,dst/p.name)
    shutil.copy2(root/'campaign_spec.json',root/'data'/'campaign_spec.json')
    baseline(root/'baseline')
    smoke(root/'data')
    ref=publish(root/'data',f'experiments/architecture_sweep_clean_v2/{os.environ["GITHUB_RUN_ID"]}/data')
    write(root/'prepared.json',{'data_receipt_sha256':sha(root/'data'/'prepared_receipt.json'),
        'campaign_spec_sha256':sha(root/'campaign_spec.json'),'data_snapshot':ref['snapshot'],'fits':spec['fits']})
    log('ARCHITECTURE_SWEEP_READY',{'fits':spec['fits'],'snapshot':ref['snapshot'],'context_nodes':receipt['context_nodes']})


def smoke(path: Path) -> None:
    p=data.load(path,'multimodal');passed=[]
    cases=[Config(representation=r,head=h) for r in ('linear','mlp','regulatory','heterogeneous') for h in ('retrieval','empirical','signed')]
    cases += [Config(representation='heterogeneous',head='signed',selector=s,budget=8) for s in ('gumbel','rl','random')]
    cases += [Config(representation='heterogeneous',head='signed',edge_attention=True),
              Config(representation='heterogeneous',head='signed',recurrent=True,activity_mode='intervention')]
    for cfg in cases:
        configure_reproducible_torch(123457,torch.device('cuda'),fast_cuda=True)
        model=model_for(cfg,p);model.eval();rows=p['rows']['fit'][:4]
        pred,aux=forward(model,p,'fit',rows,cfg.selector if cfg.selector!='none' else None)
        loss=response_loss(pred,p['fit_values'][:4],p['output_scale']).mean()
        if cfg.selector=='rl':loss=loss+(torch.arange(4,device='cuda',dtype=torch.float32)*aux['log_probability']).mean()
        loss.backward()
        if not torch.isfinite(pred).all() or not torch.isfinite(loss):raise ValueError('Nonfinite real-data smoke')
        if model.selector and cfg.selector in ('rl','gumbel'):
            grad=sum(float(x.grad.abs().sum()) for x in model.selector.parameters() if x.grad is not None)
            if grad<=0:raise ValueError('Selector receives no gradient')
        passed.append(cfg.name);del model,pred,aux,loss;gc.collect();torch.cuda.empty_cache()
    del p;gc.collect();torch.cuda.empty_cache()
    write(path/'real_data_smoke.json',{'passed':passed,'count':len(passed),'real_L4_data':True,'benchmark_training':False})
    log('REAL_DATA_MODEL_CONTRACTS',{'passed':len(passed)})


def train_one(root: Path,pack: dict,cfg: Config,seed: int,folder: Path) -> dict:
    if (folder/'result.json').exists():
        r=read(folder/'result.json')
        if r['config']!=cfg.record() or r['seed']!=seed:raise ValueError('Resume configuration drift')
        return r
    folder.mkdir(parents=True,exist_ok=True)
    configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    p=transform(pack,cfg);model=model_for(cfg,p)
    parameters=sum(x.numel() for x in model.parameters() if x.requires_grad)
    optim=torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=cfg.updates,eta_min=cfg.learning_rate*.05)
    batch_size=128 if cfg.selector!='none' else 256
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    best=-float('inf');best_step=0;best_state=None;history=[];policy_updates=0;gradient_evidence={}
    binding={'config':cfg.record(),'seed':seed,'data_sha256':read(root/'data'/'prepared_receipt.json')['prepared_sha256'],
        'source_commit':os.environ.get('GITHUB_SHA'),'parameters':parameters,'batch_size':batch_size,
        'single_model':True,'HOLD_read':False}
    write(folder/'config.json',binding)
    minimum_selector_step=cfg.warmup_updates+100
    for step in range(1,cfg.updates+1):
        model.train();optim.zero_grad(set_to_none=True)
        indices=torch.randperm(len(p['rows']['fit']),device='cuda')[:batch_size];rows=p['rows']['fit'][indices]
        mode=None
        if cfg.selector!='none':
            if cfg.selector=='random':mode='random'
            elif step<=cfg.warmup_updates:mode='gumbel'
            else:mode=cfg.selector
            if step>cfg.warmup_updates:model.eval() # matched dropout-free sampled/greedy actor comparisons
        pred,aux=forward(model,p,'fit',rows,mode)
        per=response_loss(pred,p['fit_values'][indices],p['output_scale'],cfg.mse_weight)
        loss=per.mean()
        if cfg.sign_mode=='soft':loss=loss+.01*aux['sign_penalty']
        if cfg.selector=='rl' and step>cfg.warmup_updates:
            with torch.no_grad():
                greedy,_=forward(model,p,'fit',rows,'greedy')
                baseline_loss=response_loss(greedy,p['fit_values'][indices],p['output_scale'],cfg.mse_weight)
            advantage=(per-baseline_loss).detach()
            loss=loss+(advantage*aux['log_probability']).mean()-.001*aux['selector_entropy'].mean()
            policy_updates+=1
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        if not torch.isfinite(grad):raise ValueError('Nonfinite gradient')
        if step in (1,cfg.warmup_updates+1):
            gradient_evidence[str(step)]={name:float(param.grad.norm()) for name,param in model.named_parameters() if param.grad is not None}
        optim.step();scheduler.step()
        if step==1 or step%cfg.evaluation_every==0:
            model.eval()
            with torch.no_grad():
                tune,_=forward(model,p,'tune');score=float(row_correlation(tune+p['tune_shift'],p['tune_truth']).mean())
            eligible=cfg.selector=='none' or step>=minimum_selector_step
            row={'update':step,'fit_loss':float(per.detach().mean()),'tune_pd':score,
                 'checkpoint_eligible':eligible,'policy_gradient_updates':policy_updates,'seconds':time.monotonic()-start}
            history.append(row)
            if eligible and score>best+1e-8:
                best=score;best_step=step;best_state={n:v.detach().cpu().clone() for n,v in model.state_dict().items()}
            if step%100==0:log('SWEEP_LEARNING',{'candidate':cfg.name,'seed':seed,**row})
            if best_state is not None and step>=max(200,minimum_selector_step) and step-best_step>=cfg.patience:break
    if best_state is None:raise ValueError('No eligible checkpoint')
    if cfg.selector=='rl' and best_step<minimum_selector_step:raise ValueError('RL arm selected before policy training')
    model.load_state_dict(best_state);model.eval()
    cp={'state_dict':best_state,'config':cfg.record(),'seed':seed,'update':best_step,'tune_pd':best}
    torch.save(cp,folder/'checkpoint.pt');write(folder/'history.json',history)
    write(folder/'gradient_evidence.json',gradient_evidence)
    with torch.no_grad():
        tp,taux=forward(model,p,'tune');hp,haux=forward(model,p,'hold')
        tp=(tp+p['tune_shift']).cpu().numpy();hp=(hp+p['hold_shift']).cpu().numpy()
        identities=torch.cat([model.encode(p,p['rows'][s],'greedy' if model.selector else None)[0] for s in ('fit','tune','hold')]).cpu().numpy()
    if abs(float(corr64(tp,p['tune_truth'].cpu().numpy()).mean())-best)>3e-6:raise ValueError('TUNE replay drift')
    np.savez_compressed(folder/'predictions.npz',tune=tp,hold=hp,perts_tune=p['axes']['tune'],perts_hold=p['axes']['hold'],genes=p['gene_ids'])
    np.savez_compressed(folder/'identities.npz',identity=identities,ids=np.concatenate([p['ids'][p['rows'][s].cpu().numpy()] for s in ('fit','tune','hold')]))
    frozen={'checkpoint_sha256':sha(folder/'checkpoint.pt'),'prediction_sha256':sha(folder/'predictions.npz'),
        'identity_sha256':sha(folder/'identities.npz'),'config_sha256':sha(folder/'config.json'),
        'selected_update':best_step,'selection':'deployment-faithful TUNE only','HOLD_read':False}
    write(folder/'freeze.json',frozen)
    # Only evaluation opens measured HOLD. No target enters model construction,
    # subgraph selection, RL reward, predictor fitting, or checkpoint selection.
    score_source=read(root/'data'/'scoring_source.json')
    if sha(score_source['scoring_path'])!=score_source['scoring_sha256']:raise ValueError('Scoring input changed')
    with np.load(score_source['scoring_path'],allow_pickle=False) as z:
        np.testing.assert_array_equal(z['perts_hold'],p['axes']['hold'])
        hold_truth=z['global_delta_hold'].copy()
    tf=(p['root_regulator'][p['rows']['hold']]>=0).cpu().numpy()
    hm,hs=diagnostics(hp,hold_truth,tf)
    tm,ts=diagnostics(tp,p['tune_truth'].cpu().numpy(),(p['root_regulator'][p['rows']['tune']]>=0).cpu().numpy())
    np.savez_compressed(folder/'scores.npz',hold=hs,tune=ts)
    sv=np.linalg.svd(identities-identities.mean(0),compute_uv=False)
    result={**binding,'status':'SCORED','selected_update':best_step,'trained_updates':step,
        'policy_gradient_updates':policy_updates,'selected_after_policy_training':best_step>=minimum_selector_step if cfg.selector=='rl' else None,
        'tune':tm,'hold':hm,'history_file':'history.json','seconds':time.monotonic()-start,
        'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'frozen_prediction_sha256':frozen['prediction_sha256'],
        'identity_effective_rank':float(np.exp(-np.sum((sv/sv.sum())*np.log(np.maximum(sv/sv.sum(),1e-12))))),
        'identity_mean_norm':float(np.linalg.norm(identities,axis=1).mean()),
        'incumbent_modified':False,'whole_campaign_complete':False,'no_ensemble':True}
    if model.reg is not None:
        matrix=model.reg.matrix().detach();signs=p['edge_sign']
        violations=(matrix[p['edge_tf'],p['edge_gene']]*signs<0).sum().item()
        result['regulatory_sign_violations']=int(violations)
        result['sign_check_is_independent_mechanism_validation']=False
    write(folder/'result.json',result)
    log('SWEEP_HOLD',{'candidate':cfg.name,'seed':seed,'tune_PD':tm['pearson_delta'],'hold_PD':hm['pearson_delta'],
        'selected_update':best_step,'trained_updates':step,'seconds':result['seconds'],'no_ensemble':True})
    del model,p,optim,scheduler,pred,aux,haux,taux,best_state,cp,hold_truth;gc.collect();torch.cuda.empty_cache()
    return result


def candidates(level,group):
    if group=='coupled':return coupled_configurations(level)
    if group=='controls':return [c for c in suite() if c.representation=='frozen_identity']
    cs=configurations(level)
    return cs[:24] if group=='core' else cs[24:]


def shard(root: Path,level: str,group: str,seed: int) -> None:
    folder=root/'results'/level/group/str(seed);folder.mkdir(parents=True,exist_ok=True)
    expected=candidates(level,group);p=data.load(root/'data',level)
    completed=[]
    for cfg in expected:
        result=train_one(root,p,cfg,seed,folder/cfg.name)
        completed.append({'candidate':cfg.name,'tune':result['tune']['pearson_delta'],'hold':result['hold']['pearson_delta']})
        write(folder/'progress.json',{'completed':len(completed),'planned':len(expected),'models':completed,'seed':seed})
    del p;gc.collect();torch.cuda.empty_cache()
    # A fresh Python process reloads all checkpoint/data values and verifies them.
    subprocess.run([sys.executable,'-u','-m','rico.research.architecture_sweep.runner','verify',
        '--root',str(root),'--level',level,'--group',group,'--seed',str(seed)],check=True)
    ref=publish(folder,f'experiments/architecture_sweep_clean_v2/{root.name}/{level}/{group}/{seed}')
    log('SWEEP_SHARD_PINNED',{'level':level,'group':group,'seed':seed,'fits':len(completed),'snapshot':ref['snapshot']})


def verify(root,level,group,seed):
    p=data.load(root/'data',level);folder=root/'results'/level/group/str(seed);results=[]
    scoring=read(root/'data'/'scoring_source.json')
    with np.load(scoring['scoring_path'],allow_pickle=False) as z:truth={s:z['global_delta_'+s].copy() for s in ('tune','hold')}
    for cfg in candidates(level,group):
        out=folder/cfg.name;binding=read(out/'config.json');frozen=read(out/'freeze.json');result=read(out/'result.json')
        for file,key in (('checkpoint.pt','checkpoint_sha256'),('predictions.npz','prediction_sha256'),('config.json','config_sha256')):
            if sha(out/file)!=frozen[key]:raise ValueError('Frozen source changed: '+file)
        configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
        torch.use_deterministic_algorithms(True,warn_only=True);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
        d=transform(p,cfg);model=model_for(cfg,d)
        cp=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)
        if cp['config']!=cfg.record():raise ValueError('Checkpoint configuration mismatch')
        model.load_state_dict(cp['state_dict']);model.eval();errors={}
        with np.load(out/'predictions.npz',allow_pickle=False) as saved:
            with torch.no_grad():
                for split in ('tune','hold'):
                    pred,_=forward(model,d,split);pred=(pred+d[split+'_shift']).cpu().numpy()
                    np.testing.assert_allclose(pred,saved[split],atol=2e-6,rtol=2e-5)
                    pd=float(corr64(saved[split],truth[split]).mean())
                    if abs(pd-result[split]['pearson_delta'])>1e-10:raise ValueError('Independent score mismatch')
                    errors[split]={'max_abs_prediction_error':float(np.max(np.abs(pred-saved[split]))),'numpy64_PD':pd}
        receipt={'status':'VERIFIED','fresh_process':True,'errors':errors,'result_sha256':sha(out/'result.json'),
            'frozen_sha256':sha(out/'freeze.json'),'checkpoint_replayed':True,'incumbent_modified':False}
        write(out/'independent_verification.json',receipt);results.append({'candidate':cfg.name,**errors})
        del model,cp,d;gc.collect();torch.cuda.empty_cache()
    write(folder/'verified.json',{'status':'VERIFIED','fits':len(results),'predictions':2*len(results),'models':results})


def aggregate(root: Path, coupled: bool=False) -> dict:
    active_suite=coupled_suite() if coupled else suite()
    planned=len(active_suite)*len(data.SEEDS)
    records=[];missing=[];unverified=[]
    for cfg in active_suite:
        group='coupled' if coupled else 'controls' if cfg.representation=='frozen_identity' else 'core' if cfg in configurations(cfg.alphagenome)[:24] else 'extensions'
        for seed in data.SEEDS:
            path=root/'results'/cfg.alphagenome/group/str(seed)/cfg.name
            if not (path/'result.json').exists():missing.append({'candidate':cfg.name,'seed':seed});continue
            r=read(path/'result.json');records.append(r)
            v=path/'independent_verification.json'
            if not v.exists() or read(v)['result_sha256']!=sha(path/'result.json'):unverified.append({'candidate':cfg.name,'seed':seed})
    rows=[]
    for cfg in active_suite:
        rs=[r for r in records if r['config']==cfg.record()]
        if len(rs)!=3:continue
        rows.append({'candidate':cfg.name,'mean_tune_PD':float(np.mean([r['tune']['pearson_delta'] for r in rs])),
            'canonical_hold_PD':next(r['hold']['pearson_delta'] for r in rs if r['seed']==123457),
            'mean_hold_PD':float(np.mean([r['hold']['pearson_delta'] for r in rs])),
            'per_seed_hold_PD':{str(r['seed']):r['hold']['pearson_delta'] for r in rs},'parameters':rs[0]['parameters']})
    rows.sort(key=lambda r:(-r['mean_tune_PD'],r['parameters'],r['candidate']))
    complete=not missing and not unverified and len(records)==planned
    result={'schema':'rico.clean.architecture-sweep.summary.v2','planned_fits':planned,'completed_fits':len(records),
        'complete':complete,'missing':missing,'unverified':unverified,'configuration_ranking_by_mean_TUNE':rows,
        'TUNE_selected_candidate':rows[0] if complete else None,'incumbent':read(root/'baseline'/'result.json'),
        'incumbent_modified':False,'new_default_promoted':False,'ensemble':False,
        'qualification':'HOLD repeatedly inspected; selection by mean TUNE only; no automatic partial-campaign promotion'}
    out=root/'aggregate';out.mkdir(exist_ok=True);write(out/'summary.json',result)
    table=['# Clean architecture sweep','',f'Completed {len(records)}/{planned} fits. Full verified campaign: {complete}.','',
           '| Candidate | Mean TUNE PD | Canonical HOLD PD | Mean HOLD PD |','|---|---:|---:|---:|']
    table += [f"| {r['candidate']} | {r['mean_tune_PD']:.9f} | {r['canonical_hold_PD']:.9f} | {r['mean_hold_PD']:.9f} |" for r in rows]
    (out/'REPORT.md').write_text('\n'.join(table)+'\n')
    publish(out,f'experiments/architecture_sweep_clean_v2/{root.name}/aggregate')
    log('ARCHITECTURE_SWEEP_AGGREGATE',{'complete':complete,'completed':len(records),'selected':result['TUNE_selected_candidate']})
    if not complete:raise RuntimeError('Incomplete campaign: no promotion is permitted')
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=('prepare','shard','verify','aggregate','aggregate_coupled'))
    ap.add_argument('--root',required=True,type=Path);ap.add_argument('--level',choices=data.LEVELS,default='off')
    ap.add_argument('--group',choices=('core','extensions','controls','coupled'),default='core')
    ap.add_argument('--seed',type=int,choices=data.SEEDS,default=123457);a=ap.parse_args()
    if a.phase=='prepare':prepare(a.root)
    elif a.phase=='shard':shard(a.root,a.level,a.group,a.seed)
    elif a.phase=='verify':verify(a.root,a.level,a.group,a.seed)
    else:aggregate(a.root,coupled=a.phase=='aggregate_coupled')

if __name__=='__main__':main()
