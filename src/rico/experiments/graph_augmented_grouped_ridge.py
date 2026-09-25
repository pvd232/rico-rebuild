"""Grouped ridge on self priors plus independently normalized PPI-neighbor priors.

Preserve the four self blocks, ridge target64, asymmetric shared Hopfield, donor
KL, full FIT memory and predicted-control shift. Compare real graph context to
one degree-preserving rewired graph. Every setting receives three seeds, identical
TUNE selection, HOLD reporting and a fresh-process replay. No production mutation.
"""
from __future__ import annotations

import argparse
import os
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
import torch
from torch.nn import functional as F

from rico.domain import graph_context_ridge as graph
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_family64_stable as stable
from rico.experiments import asymmetric_ppi_soft_bias as prior

SEEDS = base.SEEDS
ORDER = base.NAMES
PENALTY_MULTIPLIERS = (.25, 1., 4., 16., 64.)
TARGET_SOURCE = prior.LEGACY / 'fold_family64.npz'
CONFIGS = [dict(name='original',graph='off',penalty_multiplier=None,cached=True),
           dict(name='refit_off',graph='off',penalty_multiplier=None,cached=False)] + [
    dict(name=g+'_p'+str(r).replace('.','p'),graph=g,penalty_multiplier=r,cached=False)
    for g in ('real','rewired') for r in PENALTY_MULTIPLIERS]


def code() -> dict:
    return {**stable.code_receipt(),str(Path(prior.__file__)):base.sha(Path(prior.__file__)),
            str(Path(graph.__file__)):base.sha(Path(graph.__file__)),str(Path(__file__)):base.sha(Path(__file__))}


def hashes(out: Path) -> dict:
    return {str(p.relative_to(out)):base.sha(p) for p in out.rglob('*') if p.is_file() and p.suffix!='.log'}


def load_raw(data:dict,hold:dict) -> tuple[np.ndarray,dict,dict,np.ndarray,sp.csr_matrix]:
    catalog=base.load_gene_catalog(data['paths']['catalog'])
    ids=np.asarray([g.hgnc_id for g in catalog.genes],dtype=str)
    lookup={x:i for i,x in enumerate(ids)}
    rows={s:np.asarray([lookup[x] for x in ii],dtype=np.int64) for s,ii in
          [('fit',data['ids']),('tune',data['tune_ids']),('hold',hold['ids'])]}
    joined=np.concatenate(list(rows.values()))
    if len(ids)!=2057 or len(joined)!=len(ids) or len(set(joined))!=len(ids):
        raise ValueError('catalog and split axes do not partition the 2057-node graph')
    parts=[]; widths={}
    for name in ORDER:
        p=base.load_prior_build(data['paths'][name],catalog=catalog)
        np.testing.assert_array_equal(np.asarray(p.hgnc_ids,dtype=str),ids)
        x=np.asarray(p.matrix,dtype=np.float32)
        if not np.isfinite(x).all(): raise ValueError('nonfinite prior '+name)
        parts.append(x); widths[name]=x.shape[1]
    if base.sha(prior.EDGE)!=prior.EDGE_SHA: raise RuntimeError('PPI graph drift')
    with np.load(prior.EDGE,allow_pickle=False) as z:
        u,v=z['row_a'].astype(np.int64),z['row_b'].astype(np.int64)
    ok=(u>=0)&(v>=0)&(u<len(ids))&(v<len(ids))&(u!=v)
    u,v=u[ok],v[ok]
    a=sp.csr_matrix((np.ones(2*len(u),dtype=np.float32),(np.r_[u,v],np.r_[v,u])),shape=(len(ids),len(ids)))
    a.sum_duplicates(); a.data[:]=1.; a.setdiag(0); a.eliminate_zeros(); a.sort_indices()
    if a.nnz!=2*92984 or (a!=a.T).nnz: raise ValueError('PPI graph count/asymmetry mismatch')
    return np.concatenate(parts,axis=1),widths,rows,ids,a


def target(data:dict) -> np.ndarray:
    with np.load(TARGET_SOURCE,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],data['ids'])
        y=z['target64'].copy()
    if y.shape!=(1427,64) or not np.isfinite(y).all(): raise ValueError('target64 shape or values')
    return y


def regression(self_aug:dict,context:dict|None,y:np.ndarray,widths:dict,rho:float|None) -> dict:
    # Explicit source order is semantic. JSON dictionary ordering is not used.
    prior.precise()
    w={n:int(widths[n]) for n in ORDER}
    penalties={n:(.125 if n=='ppi_spectral' else 1.) for n in ORDER}
    names=list(ORDER)
    if context is None:
        aug=self_aug
    else:
        aug={s:np.concatenate((self_aug[s][:,:-1],context[s],self_aug[s][:,-1:]),axis=1) for s in ('fit','all')}
        for n in ORDER:
            key='context_'+n; names.append(key); w[key]=widths[n]; penalties[key]=penalties[n]*float(rho)
    cfg=base.Family64Config(source_names=tuple(names),penalties=penalties,ridge_scale=100000.,
                           dimensions=64,target_mode='direct_whiten_svd64',refit_scope='fit_only',compute_device='cuda')
    return base._grouped_ridge_predictions(aug,{'fit':y},w,cfg)


def descriptors(raw_prediction:dict,rows:dict) -> dict:
    fit=base.scale_family(raw_prediction['fit'],raw_prediction['fit'])
    all_z=base.scale_family(raw_prediction['fit'],raw_prediction['all'])
    all_z[rows['fit']]=fit
    return dict(fit=fit,tune=all_z[rows['tune']],hold=all_z[rows['hold']],all_identity=all_z,
                raw_fit=raw_prediction['fit'],raw_all=raw_prediction['all'])


def unit_checks() -> dict:
    a=sp.csr_matrix(np.array([[0,1,1],[1,0,0],[0,0,0]],dtype=np.float32))
    x=np.array([[1,2],[3,4],[5,8]],dtype=np.float32)
    np.testing.assert_array_equal(graph.neighbor_means(x,a),np.array([[4,6],[1,2],[0,0]],dtype=np.float32))
    x=np.arange(30,dtype=np.float32).reshape(10,3)
    c,s=graph.normalize_context(x,x,('b','a'),{'b':1,'a':2})
    _,t=graph.normalize_context(x,x*100,('b','a'),{'a':2,'b':1})
    for k in ('mean','std','scale'): np.testing.assert_array_equal(s[k],t[k])
    return dict(one_hop_mean_exact=True,isolated_context_zero=True,query_independent_normalizer=True,
                explicit_order_not_json_order=True)


def prepare(out:Path) -> None:
    out.mkdir(parents=True,exist_ok=True)
    if (out/'experiment_spec.json').exists(): raise FileExistsError('existing experiment')
    data=base.load_inputs(); hold=prior.load_hold_inputs(data)
    source=stable.check_source(data)
    raw,widths,rows,ids,a=load_raw(data,hold)
    split=np.empty(len(ids),dtype=np.int64)
    for j,s in enumerate(('fit','tune','hold')): split[rows[s]]=j
    plan=dict(study='graph_augmented_grouped_ridge',run_id=os.environ.get('GITHUB_RUN_ID'),commit=os.environ.get('GITHUB_SHA'),
        code=code(),inputs=data['manifest'],target_source=dict(path=str(TARGET_SOURCE),sha256=base.sha(TARGET_SOURCE)),source=source,
        graph_source=dict(path=str(prior.EDGE),sha256=prior.EDGE_SHA),source_order=list(ORDER),widths=widths,
        configs=CONFIGS,seeds=SEEDS,context='row-normalized binary PPI times raw external priors; one hop; zero isolated rows',
        self_normalization='unchanged historical FIT mean/std; std<=1e-6 becomes 1',
        context_normalization='independent FIT-only statistics; 1% within-block RMS std floor, absolute minimum 1e-6',
        null='5 accepted double-edge swaps per edge within split-pair blocks; preserve each named node degree to every split',
        null_seed=81173,context_penalty='rho times corresponding self block penalty; self remains 1e5*[1,.125,1,1]',
        off='original cached identity exact; independently rebuilt off control quantifies numerical reconstruction differences',
        target='reuse frozen FIT-only direct-whiten-SVD64 target; no SVD recomputation',
        downstream='same shared HopfieldEncoder(192,384,128); Q=[0,0,F], K=[0,observed Response64,F]',
        training=dict(updates=90,lr=.0002,weight_decay=.001,clip=5.,loss='original donor KL',temperature=.041,teacher_temperature=.043),
        selection='per-model checkpoint/policy on TUNE; common context penalty by three-seed mean TUNE, off included',
        hold_reporting='all settings and all seeds in this workflow, frozen before truth; repeated developmental benchmark',
        integration='context feature ablation within grouped ridge; separate canonical identity and downstream adapter, not claimed V1 GNN',
        frozen=['self priors','response coordinates','FIT donor responses','coefficient teacher','predicted control and gene shifts'],promotion=False)
    base.save_json(out/'experiment_spec.json',plan); base.save_json(out/'unit_checks.json',unit_checks())
    base.log('GRAPH_RIDGE_PLAN',dict(configs=CONFIGS,seeds=SEEDS,node_count=len(ids),edges=a.nnz//2))
    null,null_info=graph.rewire_degree_preserving(a,split,seed=81173,swaps_per_edge=5)
    sp.save_npz(out/'real_graph.npz',a); sp.save_npz(out/'rewired_graph.npz',null)
    base.save_json(out/'rewire_receipt.json',null_info); base.log('GRAPH_RIDGE_REWIRED',null_info)
    y=target(data); np.savez_compressed(out/'target64.npz',target=y,ids=data['ids'])
    self_aug=base._standardize_family64_sources({'fit':raw[rows['fit']],'all':raw})
    context={}; context_stats={}
    for name,g in [('real',a),('rewired',null)]:
        means=graph.neighbor_means(raw,g)
        cc,stats=graph.normalize_context(means[rows['fit']],means,ORDER,widths)
        # Independent implementation check against the already-used variance-floor function.
        old,old_stats=stable.stable_augment(means[rows['fit']],means,{n:widths[n] for n in ORDER})
        np.testing.assert_array_equal(cc['fit'],old['fit'][:,:-1]); np.testing.assert_array_equal(cc['all'],old['query'][:,:-1])
        for k in ('mean','std','scale'): np.testing.assert_array_equal(stats[k],old_stats[k])
        context[name]=cc; context_stats[name]=stats['blocks']
        np.savez_compressed(out/(name+'_normalizer.npz'),**{k:stats[k] for k in ('mean','std','scale')})
    records=[]
    for cfg in CONFIGS:
        if cfg['cached']:
            z=np.empty((len(ids),64),dtype=np.float32)
            pack=dict(fit=data['fit'][:,128:].copy(),tune=data['tune'][:,128:].copy(),hold=hold['family'].copy())
            for s in rows:z[rows[s]]=pack[s]
            pack['all_identity']=z
            diag=dict(cached_exact=True)
        else:
            p=regression(self_aug,context.get(cfg['graph']),y,widths,cfg['penalty_multiplier'])
            pack=descriptors(p,rows)
            diag=dict(fit_target_rmse=float(np.sqrt(np.mean((p['fit'].astype(float)-y)**2))),
                      identity_absmax=float(np.abs(pack['all_identity']).max()))
            if cfg['graph']=='off':
                for s,old in [('fit',data['family_fit']),('tune',data['family_tune'])]:
                    actual=p['fit'] if s=='fit' else p['all'][rows[s]]
                    np.testing.assert_allclose(actual,old,rtol=1e-4,atol=2e-6)
                    diag[s+'_raw_rmse']=float(np.sqrt(np.mean((actual.astype(float)-old)**2)))
                for s,old in [('fit',data['fit'][:,128:]),('tune',data['tune'][:,128:]),('hold',hold['family'])]:
                    np.testing.assert_allclose(pack[s],old,rtol=3e-4,atol=3e-4)
                    diag[s+'_descriptor_rmse']=float(np.sqrt(np.mean((pack[s].astype(float)-old)**2)))
        if not all(np.isfinite(pack[s]).all() for s in ('fit','tune','hold')): raise ValueError('invalid descriptor')
        path=out/(cfg['name']+'_family64.npz')
        np.savez_compressed(path,**pack,ids=ids,**{s+'_ids':ii for s,ii in [('fit',data['ids']),('tune',data['tune_ids']),('hold',hold['ids'])]})
        row=dict(config=cfg,path=str(path),sha256=base.sha(path),diagnostics=diag)
        records.append(row); base.log('GRAPH_RIDGE_FEATURES',row)
    base.save_json(out/'prepared.json',dict(code=code(),inputs=data['manifest'],records=records,normalization=context_stats,
        graph=null_info,artifact_hashes=hashes(out),hold_truth_arrays_decoded=0))


def check_prepared(out:Path) -> tuple[dict,dict,dict]:
    p=prior.read(out/'prepared.json'); data=base.load_inputs(); plan=prior.read(out/'experiment_spec.json')
    if p['code']!=code() or p['inputs']!=data['manifest']: raise RuntimeError('code/input drift')
    if base.sha(TARGET_SOURCE)!=plan['target_source']['sha256']: raise RuntimeError('target64 source drift')
    if base.sha(prior.EDGE)!=prior.EDGE_SHA: raise RuntimeError('graph drift')
    for rel,h in p['artifact_hashes'].items():
        if base.sha(out/rel)!=h: raise RuntimeError('prepared output drift '+rel)
    return p,data,prior.load_hold_inputs(data)


def make_tensors(data:dict,hold:dict,path:Path) -> dict:
    d=prior.make_tensors(data,hold,{})
    with np.load(path,allow_pickle=False) as z:
        for s,ii in [('fit',data['ids']),('tune',data['tune_ids']),('hold',hold['ids'])]:
            np.testing.assert_array_equal(z[s+'_ids'],ii)
        ff,ft,fh=(prior.tensor(z[s].copy()) for s in ('fit','tune','hold'))
    d['qfit'],d['kfit']=base.views(ff,prior.tensor(data['response']))
    for s,f in [('tune',ft),('hold',fh)]: d['q'+s]=torch.cat((torch.zeros_like(f),torch.zeros_like(f),f),1)
    return d


def train_one(data:dict,d:dict,out:Path,seed:int,cfg:dict,family_path:str) -> dict:
    base.configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
    model=base.HopfieldEncoder(192,384,128).cuda(); initial=base.state_sha(model.state_dict())
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-3,fused=True)
    best=chosen=None; history=[]; searches=[]
    for epoch in range(1,91):
        model.train(); opt.zero_grad(set_to_none=True)
        logits=prior.similarity(model,d,'fit',0.,False)/.041; logits.fill_diagonal_(-1e9)
        loss=F.kl_div(F.log_softmax(logits,dim=1),d['target'],reduction='batchmean')
        loss.backward(); norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.).cpu())
        if not np.isfinite(norm) or not np.isfinite(float(loss.detach().cpu())): raise RuntimeError('nonfinite training')
        opt.step()
        if epoch in base.EPOCHS:
            b,grid=prior.evaluate(model,d,epoch,0.,False); searches.extend(grid)
            history.append(dict(epoch=epoch,loss=float(loss.detach().cpu()),best=b))
            if best is None or b['tune_pd']>best['tune_pd']:
                best=b; chosen={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    assert best is not None and chosen is not None
    model.load_state_dict(chosen)
    scores=base.correlation(prior.predict(model,d,'tune',best,0.,False),d['truth']).cpu().numpy()
    if abs(float(scores.mean())-best['tune_pd'])>1e-7: raise RuntimeError('selected TUNE replay mismatch')
    parity=None
    if cfg['cached']:
        old=torch.load(prior.LEGACY/str(seed)/'historical.pt',map_location='cpu',weights_only=False)
        diff=max(float((chosen[k]-old['state_dict'][k]).abs().max()) for k in chosen)
        if diff!=0 or best!=old['best']: raise RuntimeError('historical baseline mismatch')
        parity=dict(max_abs_tensor_difference=diff,source_sha256=base.sha(prior.LEGACY/str(seed)/'historical.pt'))
    folder=out/str(seed); folder.mkdir(exist_ok=True); name=cfg['name']; path=folder/(name+'.pt')
    torch.save(dict(state_dict=chosen,policy=best,seed=seed,config=cfg),path)
    np.savez_compressed(folder/(name+'_tune.npz'),scores=scores,perts_tune=data['tune_axis'])
    record=dict(name=name,config=cfg,seed=seed,policy=best,checkpoint_path=str(path),checkpoint_sha256=base.sha(path),
        state_sha256=base.state_sha(chosen),initial_state_sha256=initial,family_path=family_path,parity=parity)
    base.save_json(folder/(name+'.json'),dict(**record,history=history,searches=searches))
    base.log('GRAPH_RIDGE_TUNE',record)
    return record


def train(out:Path) -> None:
    if (out/'freeze.json').exists(): raise FileExistsError('training already frozen')
    start=time.time(); prepared,data,hold=check_prepared(out); records=[]
    for feat in prepared['records']:
        d=make_tensors(data,hold,Path(feat['path']))
        for seed in SEEDS: records.append(train_one(data,d,out,seed,feat['config'],feat['path']))
        base.save_json(out/'partial_tune.json',records)
    for seed in SEEDS:
        if len({r['initial_state_sha256'] for r in records if r['seed']==seed})!=1: raise RuntimeError('unpaired seeds')
    means={c['name']:float(np.mean([r['policy']['tune_pd'] for r in records if r['name']==c['name']])) for c in CONFIGS}
    selected={g:max(['original']+[c['name'] for c in CONFIGS if c['graph']==g],key=lambda n:means[n]) for g in ('real','rewired')}
    positive={g:max([c['name'] for c in CONFIGS if c['graph']==g],key=lambda n:means[n]) for g in ('real','rewired')}
    freeze=dict(status='frozen',code=code(),inputs=data['manifest'],records=records,mean_tune=means,
        selected_with_off=selected,selected_positive=positive,artifact_hashes=hashes(out),elapsed_seconds=time.time()-start,
        hold_truth_arrays_decoded=0,run_id=os.environ.get('GITHUB_RUN_ID'),torch=torch.__version__,numpy=np.__version__,
        scipy=scipy.__version__,python=platform.python_version(),device=torch.cuda.get_device_name(0))
    base.save_json(out/'freeze.json',freeze)
    base.log('GRAPH_RIDGE_FROZEN',{k:freeze[k] for k in ('mean_tune','selected_with_off','selected_positive','elapsed_seconds','hold_truth_arrays_decoded')})


def check_frozen(out:Path) -> tuple[dict,dict,dict]:
    frozen=prior.read(out/'freeze.json'); _,data,hold=check_prepared(out)
    if frozen['code']!=code() or frozen['inputs']!=data['manifest']: raise RuntimeError('frozen code/input drift')
    for rel,h in frozen['artifact_hashes'].items():
        if base.sha(out/rel)!=h: raise RuntimeError('frozen output drift '+rel)
    return frozen,data,hold


def load_model(r:dict) -> torch.nn.Module:
    if base.sha(Path(r['checkpoint_path']))!=r['checkpoint_sha256']: raise RuntimeError('checkpoint drift')
    p=torch.load(r['checkpoint_path'],map_location='cpu',weights_only=False)
    if p['policy']!=r['policy'] or base.state_sha(p['state_dict'])!=r['state_sha256']: raise RuntimeError('state/selection drift')
    base.configure_reproducible_torch(r['seed'],torch.device('cuda'),fast_cuda=True)
    model=base.HopfieldEncoder(192,384,128).cuda(); model.load_state_dict(p['state_dict']); model.eval(); model.requires_grad_(False)
    return model


def predict(out:Path) -> None:
    if (out/'prediction_manifest.json').exists(): raise FileExistsError('predictions already frozen')
    frozen,data,hold=check_frozen(out); records=[]; active=None
    for r in frozen['records']:
        if active!=r['name']: d=make_tensors(data,hold,Path(r['family_path'])); active=r['name']
        m=load_model(r)
        v=base.correlation(prior.predict(m,d,'tune',r['policy'],0.,False),d['truth']).cpu().numpy()
        folder=out/str(r['seed'])
        with np.load(folder/(r['name']+'_tune.npz'),allow_pickle=False) as z:
            np.testing.assert_allclose(v,z['scores'],rtol=0,atol=1e-7)
        p=prior.predict(m,d,'hold',r['policy'],0.,False).cpu().numpy()
        path=folder/(r['name']+'_prediction.npz')
        np.savez_compressed(path,prediction=p,perts_hold=hold['axis'],response_gene_ids=hold['genes'])
        records.append(dict(name=r['name'],seed=r['seed'],path=str(path),sha256=base.sha(path)))
    receipt=dict(status='predictions_frozen',freeze_sha256=base.sha(out/'freeze.json'),records=records,hold_truth_arrays_decoded=0)
    base.save_json(out/'prediction_manifest.json',receipt)
    base.log('GRAPH_RIDGE_PREDICTED',dict(models=len(records),hold_truth_arrays_decoded=0))


def check_predictions(out:Path) -> None:
    p=prior.read(out/'prediction_manifest.json')
    if p['freeze_sha256']!=base.sha(out/'freeze.json'): raise RuntimeError('freeze drift')
    for r in p['records']:
        if base.sha(Path(r['path']))!=r['sha256']: raise RuntimeError('prediction drift')


def score(out:Path) -> None:
    if (out/'summary.json').exists(): raise FileExistsError('already scored')
    frozen,data,hold=check_frozen(out); check_predictions(out); truth=prior.truth_hold(data,hold)
    results=[]; vectors={}
    for r in frozen['records']:
        folder=out/str(r['seed']); name=r['name']
        with np.load(folder/(name+'_prediction.npz'),allow_pickle=False) as z: p=z['prediction'].copy()
        v=base.correlation(prior.tensor(p),prior.tensor(truth)).cpu().numpy()
        np.testing.assert_allclose(v,prior.corr64(p,truth),rtol=0,atol=5e-7)
        pd=float(v.mean())
        if name=='original' and r['seed']==SEEDS[0] and abs(pd-.5707383155822754)>1e-7: raise RuntimeError('HOLD baseline drift')
        np.savez_compressed(folder/(name+'_hold_scores.npz'),scores=v,perts_hold=hold['axis'])
        row=dict(name=name,seed=r['seed'],config=r['config'],policy=r['policy'],tune_pd=r['policy']['tune_pd'],hold_pd=pd)
        results.append(row); vectors.setdefault(name,[]).append(v.astype(float)); base.log('GRAPH_RIDGE_HOLD',row)
    agg=[]
    for c in CONFIGS:
        rr=[r for r in results if r['name']==c['name']]
        agg.append(dict(**c,canonical_tune=rr[0]['tune_pd'],mean_tune=float(np.mean([r['tune_pd'] for r in rr])),
            canonical_hold=rr[0]['hold_pd'],mean_hold=float(np.mean([r['hold_pd'] for r in rr])),
            per_seed_hold=[r['hold_pd'] for r in rr],epochs=[r['policy']['epoch'] for r in rr]))
    pairs=[('refit_off','original')]
    for c in CONFIGS:
        if c['graph']=='real':
            null=next(n['name'] for n in CONFIGS if n['graph']=='rewired' and n['penalty_multiplier']==c['penalty_multiplier'])
            pairs.extend([(c['name'],'original'),(c['name'],null)])
    ix=np.random.default_rng(718).integers(0,273,size=(10000,273)); contrasts=[]
    for a,b in pairs:
        delta=np.stack(vectors[a])-np.stack(vectors[b]); mean=delta.mean(0)
        contrasts.append(dict(candidate=a,reference=b,mean_delta=float(mean.mean()),per_seed_delta=delta.mean(1).tolist(),
            conditional_95pct=np.quantile(mean[ix].mean(1),[.025,.975]).tolist()))
    summary=dict(run_id=os.environ.get('GITHUB_RUN_ID'),aggregate=agg,results=results,contrasts=contrasts,
        selected_with_off=frozen['selected_with_off'],selected_positive=frozen['selected_positive'],
        hold_evaluated=True,models=len(results),promotion=False,optimizer_updates_after_freeze=0,
        qualification='TUNE selections; repeatedly used developmental HOLD; fixed-model perturbation bootstrap, not selection-adjusted',
        freeze_sha256=base.sha(out/'freeze.json'),prediction_manifest_sha256=base.sha(out/'prediction_manifest.json'))
    base.save_json(out/'summary.json',summary); base.log('GRAPH_RIDGE_SUMMARY',{k:v for k,v in summary.items() if k!='results'})


def verify(out:Path) -> None:
    frozen,data,hold=check_frozen(out); check_predictions(out)
    raw,widths,rows,ids,a=load_raw(data,hold); prepared=prior.read(out/'prepared.json')
    np.testing.assert_array_equal(a.toarray(),sp.load_npz(out/'real_graph.npz').toarray())
    split=np.empty(len(ids),dtype=np.int64)
    for j,s in enumerate(('fit','tune','hold')):split[rows[s]]=j
    null,receipt=graph.rewire_degree_preserving(a,split,seed=81173,swaps_per_edge=5)
    if receipt!=prior.read(out/'rewire_receipt.json'): raise RuntimeError('rewiring replay mismatch')
    np.testing.assert_array_equal(null.toarray(),sp.load_npz(out/'rewired_graph.npz').toarray())
    y=target(data); self_aug=base._standardize_family64_sources({'fit':raw[rows['fit']],'all':raw}); contexts={}
    for name,g in [('real',a),('rewired',null)]:
        means=graph.neighbor_means(raw,g); contexts[name],stats=graph.normalize_context(means[rows['fit']],means,ORDER,widths)
        with np.load(out/(name+'_normalizer.npz'),allow_pickle=False) as z:
            for k in ('mean','std','scale'):np.testing.assert_array_equal(z[k],stats[k])
    replayed=0
    for c in CONFIGS:
        if c['cached']:continue
        p=regression(self_aug,contexts.get(c['graph']),y,widths,c['penalty_multiplier']); pack=descriptors(p,rows)
        with np.load(out/(c['name']+'_family64.npz'),allow_pickle=False) as z:
            for k,v in pack.items(): np.testing.assert_array_equal(v,z[k])
        replayed+=1
    truth=prior.truth_hold(data,hold); active=None
    for r in frozen['records']:
        if active!=r['name']: d=make_tensors(data,hold,Path(r['family_path'])); active=r['name']
        m=load_model(r); p=prior.predict(m,d,'hold',r['policy'],0.,False).cpu().numpy(); folder=out/str(r['seed']); name=r['name']
        with np.load(folder/(name+'_prediction.npz'),allow_pickle=False) as z:np.testing.assert_array_equal(p,z['prediction'])
        with np.load(folder/(name+'_hold_scores.npz'),allow_pickle=False) as z:np.testing.assert_allclose(prior.corr64(p,truth),z['scores'],rtol=0,atol=5e-7)
        v=base.correlation(prior.predict(m,d,'tune',r['policy'],0.,False),d['truth']).cpu().numpy()
        with np.load(folder/(name+'_tune.npz'),allow_pickle=False) as z:np.testing.assert_allclose(v,z['scores'],rtol=0,atol=1e-7)
    summary=prior.read(out/'summary.json'); byname={r['name']:r for r in summary['aggregate']}
    text=['# Graph-augmented grouped ridge: measured results','',f"Run `{os.environ.get('GITHUB_RUN_ID')}`; commit `{os.environ.get('GITHUB_SHA')}`.",'',
          'All rows use TUNE-selected checkpoints and the same three seeds. Means are not ensembles. HOLD is a developmental benchmark.','',
          '| Configuration | Context penalty multiplier | Mean TUNE | Canonical HOLD PD | Mean HOLD PD |','|---|---:|---:|---:|---:|']
    for c in CONFIGS:
        r=byname[c['name']]; text.append(f"| {r['name']} | {r['penalty_multiplier']} | {r['mean_tune']:.9f} | {r['canonical_hold']:.9f} | {r['mean_hold']:.9f} |")
    text+=['', 'TUNE-selected settings including context off: '+str(summary['selected_with_off']),
           'TUNE-selected positive context settings: '+str(summary['selected_positive']), '',
           'Self preprocessing and ridge target64 are unchanged. Context is the raw one-hop neighbor mean for each existing prior, separately FIT-normalized. Its penalty is a multiplier of the corresponding self-prior penalty. The explicit refit-off control quantifies reconstruction arithmetic.',
           'The null preserves every named node degree to every split using five accepted double-edge swaps per edge. It is one finite rewiring chain, not a proven uniformly random graph. Graph node count remains 2057.',
           'All trained checkpoints and prediction matrices were frozen before opening HOLD truth. Independent NumPy float64 scoring checked every row. No model was promoted.',
           f'Rebuilt regressions: {replayed}; replayed models: {len(frozen["records"])}; graph and normalization regenerated; descriptors and predictions exact.',
           '', 'This is the agreed graph-feature augmentation ablation, not the spec\'s end-to-end AlphaGenome graph encoder. It preserves the separate Perturbation Identity and Hopfield-adapter boundary.',
           '', 'Detailed seed results, paired bootstrap contrasts, input/code hashes, target64 source and all checkpoint policies are in summary.json and the execution receipts.']
    (out/'report.md').write_text('\n'.join(text)+'\n')
    receipt=dict(status='verified',run_id=os.environ.get('GITHUB_RUN_ID'),models_replayed=len(frozen['records']),regressions_rebuilt=replayed,
        graph_and_null_rebuilt=True,normalizers_rebuilt=True,descriptors_exact=True,predictions_exact=True,
        independent_numpy_scores=True,hold_evaluated=True,promoted=False,inputs_checked=len(data['manifest']),
        summary_sha256=base.sha(out/'summary.json'),outputs=hashes(out))
    base.save_json(out/'verified_receipt.json',receipt); base.log('GRAPH_RIDGE_VERIFIED',{k:v for k,v in receipt.items() if k!='outputs'})


def main() -> None:
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','train','predict','score','verify'));p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();{'prepare':prepare,'train':train,'predict':predict,'score':score,'verify':verify}[args.phase](args.output)


if __name__=='__main__':main()
