"""Matched graph-universe comparison; complete every trained arm through HOLD.

The original and corrected caches are reference controls. Both structural arms
share the exact same expanded feature files, self rows, training target, donor
bank, optimizer, selection grid, and inference-time control shift.
"""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import time
import numpy as np
import scipy.sparse as sp
import torch
from rico.experiments import graph_augmented_grouped_ridge as g
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_ppi_soft_bias as prior
from rico.experiments import graph_context_fixed_intrinsics as intrinsics
from rico.experiments import graph_context_cloud_features as features
from rico.domain import graph_context_ridge as graph

SEEDS=base.SEEDS
ORDER=base.NAMES
RHOS=(.25,1.,4.,16.,64.)
CONFIGS=[dict(name='original',graph='off',penalty_multiplier=None,cached=True,source='historical'),dict(name='corrected_off',graph='off',penalty_multiplier=None,cached=False,source='corrected'),dict(name='rebuilt_off',graph='off',penalty_multiplier=None,cached=False,source='rebuilt')]+[dict(name=kind+'_p'+str(rho).replace('.','p'),graph=kind,penalty_multiplier=rho,cached=False,source='rebuilt') for kind in ('restricted','expanded') for rho in RHOS]
FEATURES=intrinsics.V2


def code():
    return {**g.code(),str(Path(__file__)):base.sha(Path(__file__)),str(Path(intrinsics.__file__)):base.sha(Path(intrinsics.__file__)),str(Path(features.__file__)):base.sha(Path(features.__file__))}


def read(path):return json.loads(Path(path).read_text())


def check_features():
    receipt=read(FEATURES/'feature_receipt.json')
    for name,digest in receipt['outputs'].items():
        if base.sha(FEATURES/name)!=digest:raise ValueError('feature source changed '+name)
    return receipt


def matrices(data,hold):
    receipt=check_features();catalog=base.load_gene_catalog(FEATURES/'context_catalog.json');all_ids=np.asarray([x.hgnc_id for x in catalog.genes]);ids=all_ids[:2057];byid={x:i for i,x in enumerate(ids)}
    rows={s:np.asarray([byid[x] for x in axis]) for s,axis in [('fit',data['ids']),('tune',data['tune_ids']),('hold',hold['ids'])]}
    if len(set(np.concatenate(list(rows.values())).tolist()))!=2057:raise ValueError('incorrect target partition')
    raw=[];widths={}
    for name in ORDER:
        with np.load(FEATURES/(name+'.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(z['hgnc_ids'],all_ids);x=z['E'].copy()
        if not np.isfinite(x).all():raise ValueError('invalid feature values')
        raw.append(x);widths[name]=x.shape[1]
    x=np.concatenate(raw,axis=1);del raw
    corrected=[];records=read(features.RECOVERY/'artifact_manifest.json')
    stages={'gene_family':('build_gene_family','prior'),'ppi_spectral':('compress_ppi_spectral','ppi_spectral'),'grn_ppr_src':('build_multiplex_graph_diffusion','ppr_src'),'corum':('compress_corum','corum')}
    for name in ORDER:
        st,key=stages[name];r=next(r for r in records if r['stage_id']==st and r['name']==key);p=Path(r['local'])
        if base.sha(p)!=r['identity']['sha256']:raise ValueError('corrected cloud artifact changed')
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['hgnc_ids'],ids);corrected.append(z['E'].copy())
    corrected=np.concatenate(corrected,axis=1)
    if corrected.shape[1]!=x.shape[1]:raise ValueError('fixed column contract changed width')
    restricted=sp.load_npz(FEATURES/'restricted_graph.npz');expanded=sp.load_npz(FEATURES/'expanded_graph.npz')[:2057]
    if (restricted!=expanded[:,:2057]).nnz:raise ValueError('restricted graph is not exact induced target block')
    return x,corrected,widths,rows,ids,{'restricted':restricted,'expanded':expanded},receipt


def standardized(data,hold):
    x,corrected,widths,rows,ids,graphs,receipt=matrices(data,hold)
    selfdata={'rebuilt':base._standardize_family64_sources({'fit':x[rows['fit']],'all':x[:2057]}),'corrected':base._standardize_family64_sources({'fit':corrected[rows['fit']],'all':corrected})}
    contexts={};stats={}
    for name,a in graphs.items():
        degree=np.asarray(a.sum(1)).ravel().astype(np.float32);p=sp.diags(np.where(degree>0,1./np.maximum(degree,1.),0.).astype(np.float32))@a
        values=x[:2057] if name=='restricted' else x
        mean=np.asarray(p@values,dtype=np.float32)
        context,norm=graph.normalize_context(mean[rows['fit']],mean,ORDER,widths)
        contexts[name]=context;stats[name]=norm
    del x,corrected;gc.collect()
    return selfdata,contexts,stats,widths,rows,ids,receipt


def pack_original(data,hold,rows):
    result=dict(fit=data['fit'][:,128:].copy(),tune=data['tune'][:,128:].copy(),hold=hold['family'].copy());z=np.empty((2057,64),np.float32)
    for s in rows:z[rows[s]]=result[s]
    result['all_identity']=z;return result


def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'prepared.json').exists():return
    data=base.load_inputs();hold=prior.load_hold_inputs(data);selfdata,contexts,stats,widths,rows,ids,receipt=standardized(data,hold);y=g.target(data)
    spec={'configs':CONFIGS,'seeds':SEEDS,'rho_grid':RHOS,'primary_contrast':{'candidate':'expanded_p16p0','reference':'restricted_p16p0','reason':'rho 16 was selected on TUNE in the prior restricted-graph experiment; fixed before this experiment'},'additional_contrasts':'every shared rho, plus separately TUNE-selected policies with rebuilt context-off eligible','selection':'same per-model TUNE checkpoint/top-k/temperature grid; shared family penalty by mean of the three seed TUNE scores; never HOLD','fixed_feature_contract':receipt['feature_policy'],'intrinsic_target_rows_exact':receipt['intrinsic_target_rows_exact'],'feature_receipt_sha256':base.sha(FEATURES/'feature_receipt.json'),'target64_source_sha256':base.sha(g.TARGET_SOURCE),'topology':receipt['topology'],'teacher':'full FIT donor KL unchanged','decoder':'same response coefficients and predicted control gene shift','scoring':'all prespecified models scored after freeze; developmental HOLD 273 x 5000','self_normalization':'historical FIT-only mean/std with exact original constants','context_normalization':'historical independent FIT-only per-block RMS std floor','scope':'sparse mean-neighbor feature augmentation with grouped ridge, not a new jointly learned GNN','promotion':False}
    base.save_json(out/'experiment_spec.json',spec);records=[]
    for name,norm in stats.items():np.savez_compressed(out/(name+'_normalizer.npz'),**{k:norm[k] for k in ('mean','std','scale')})
    for cfg in CONFIGS:
        if cfg['cached']:pack=pack_original(data,hold,rows)
        else:pack=g.descriptors(g.regression(selfdata[cfg['source']],contexts.get(cfg['graph']),y,widths,cfg['penalty_multiplier']),rows)
        if not all(np.isfinite(pack[s]).all() for s in ('fit','tune','hold')):raise ValueError('nonfinite identity')
        p=out/(cfg['name']+'_family64.npz');np.savez_compressed(p,**pack,ids=ids,fit_ids=data['ids'],tune_ids=data['tune_ids'],hold_ids=hold['ids'])
        records.append({'config':cfg,'path':str(p),'sha256':base.sha(p)});base.log('CONTEXT_COMPARISON_PREPARED',records[-1])
    files={p.name:base.sha(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.json','.npz')}
    base.save_json(out/'prepared.json',{'code':code(),'inputs':data['manifest'],'feature_receipt_sha256':spec['feature_receipt_sha256'],'records':records,'artifact_hashes':files,'benchmark_hold_truth_arrays_decoded':0})


def check_prepared(out):
    p=read(out/'prepared.json');data=base.load_inputs()
    if p['code']!=code() or p['inputs']!=data['manifest']:raise ValueError('code or input drift')
    if p['feature_receipt_sha256']!=base.sha(FEATURES/'feature_receipt.json'):raise ValueError('feature receipt drift')
    for rel,digest in p['artifact_hashes'].items():
        if base.sha(out/rel)!=digest:raise ValueError('prepared artifact drift '+rel)
    return p,data,prior.load_hold_inputs(data)


def train(out):
    prepared,data,hold=check_prepared(out)
    if (out/'freeze.json').exists():return
    start=time.time();records=[]
    for feat in prepared['records']:
        cfg=feat['config'];d=g.make_tensors(data,hold,Path(feat['path']))
        for seed in SEEDS:
            saved=out/str(seed)/(cfg['name']+'.json')
            if saved.exists():
                r=read(saved);r={k:v for k,v in r.items() if k not in ('history','searches')}
                if base.sha(Path(r['checkpoint_path']))!=r['checkpoint_sha256'] or r['family_path']!=feat['path']:raise ValueError('resume checkpoint mismatch')
            else:r=g.train_one(data,d,out,seed,cfg,feat['path'])
            records.append(r);base.save_json(out/'partial_tune.json',records)
    if len(records)!=len(CONFIGS)*len(SEEDS):raise ValueError('missing trained configurations')
    for seed in SEEDS:
        if len({r['initial_state_sha256'] for r in records if r['seed']==seed})!=1:raise ValueError('unpaired initialization')
    means={cfg['name']:float(np.mean([r['policy']['tune_pd'] for r in records if r['name']==cfg['name']])) for cfg in CONFIGS}
    selected={kind:max(['rebuilt_off']+[c['name'] for c in CONFIGS if c['graph']==kind],key=lambda n:means[n]) for kind in ('restricted','expanded')}
    frozen={'status':'frozen','records':records,'mean_tune':means,'selected_with_off':selected,'code':code(),'inputs':data['manifest'],'prepared_sha256':base.sha(out/'prepared.json'),'feature_receipt_sha256':base.sha(FEATURES/'feature_receipt.json'),'seconds':time.time()-start,'benchmark_hold_truth_arrays_decoded':0,'primary_contrast':read(out/'experiment_spec.json')['primary_contrast']}
    base.save_json(out/'freeze.json',frozen);base.log('CONTEXT_COMPARISON_FROZEN',{'models':len(records),'selected':selected,'mean_tune':means})


def check_frozen(out):
    prepared,data,hold=check_prepared(out);frozen=read(out/'freeze.json')
    if frozen['prepared_sha256']!=base.sha(out/'prepared.json') or frozen['code']!=code():raise ValueError('frozen contract changed')
    for r in frozen['records']:
        if base.sha(Path(r['checkpoint_path']))!=r['checkpoint_sha256']:raise ValueError('frozen checkpoint changed')
    return frozen,data,hold


def predict(out):
    frozen,data,hold=check_frozen(out)
    if (out/'prediction_manifest.json').exists():return
    records=[];active=None
    for r in frozen['records']:
        if active!=r['name']:d=g.make_tensors(data,hold,Path(r['family_path']));active=r['name']
        model=g.load_model(r);tune=base.correlation(prior.predict(model,d,'tune',r['policy'],0.,False),d['truth']).cpu().numpy()
        folder=out/str(r['seed'])
        with np.load(folder/(r['name']+'_tune.npz')) as z:np.testing.assert_allclose(tune,z['scores'],rtol=0,atol=1e-7)
        prediction=prior.predict(model,d,'hold',r['policy'],0.,False).cpu().numpy();path=folder/(r['name']+'_prediction.npz');np.savez_compressed(path,prediction=prediction,perts_hold=hold['axis'],response_gene_ids=hold['genes'])
        records.append({'name':r['name'],'seed':r['seed'],'path':str(path),'sha256':base.sha(path)})
    base.save_json(out/'prediction_manifest.json',{'freeze_sha256':base.sha(out/'freeze.json'),'records':records,'benchmark_hold_truth_arrays_decoded':0});base.log('CONTEXT_PREDICTIONS_FROZEN',{'models':len(records)})


def score(out):
    frozen,data,hold=check_frozen(out);manifest=read(out/'prediction_manifest.json')
    if manifest['freeze_sha256']!=base.sha(out/'freeze.json'):raise ValueError('prediction contract changed')
    if (out/'summary.json').exists():return
    for p in manifest['records']:
        if base.sha(Path(p['path']))!=p['sha256']:raise ValueError('prediction changed')
    truth=prior.truth_hold(data,hold);results=[];vectors={}
    for r in frozen['records']:
        name=r['name'];folder=out/str(r['seed'])
        with np.load(folder/(name+'_prediction.npz')) as z:prediction=z['prediction'].copy()
        scores=base.correlation(prior.tensor(prediction),prior.tensor(truth)).cpu().numpy();np.testing.assert_allclose(scores,prior.corr64(prediction,truth),rtol=0,atol=5e-7);pd=float(scores.mean())
        if name=='original' and r['seed']==SEEDS[0] and abs(pd-.5707383155822754)>1e-7:raise ValueError('historical canonical HOLD did not replay')
        np.savez_compressed(folder/(name+'_hold_scores.npz'),scores=scores,perts_hold=hold['axis']);vectors.setdefault(name,[]).append(scores.astype(float));row={'name':name,'seed':r['seed'],'policy':r['policy'],'tune_pd':r['policy']['tune_pd'],'hold_pd':pd};results.append(row);base.log('CONTEXT_COMPARISON_HOLD',row)
    aggregate=[]
    for cfg in CONFIGS:
        rows=[r for r in results if r['name']==cfg['name']];aggregate.append({**cfg,'canonical_tune':rows[0]['tune_pd'],'mean_tune':float(np.mean([r['tune_pd'] for r in rows])),'canonical_hold':rows[0]['hold_pd'],'mean_hold':float(np.mean([r['hold_pd'] for r in rows])),'per_seed_hold':[r['hold_pd'] for r in rows]})
    pairs=[('corrected_off','original'),('rebuilt_off','corrected_off')]
    for rho in RHOS:
        token=str(rho).replace('.','p');pairs.extend([('expanded_p'+token,'restricted_p'+token),('expanded_p'+token,'rebuilt_off'),('restricted_p'+token,'rebuilt_off')])
    selected=frozen['selected_with_off'];pairs.append((selected['expanded'],selected['restricted']));indices=np.random.default_rng(718).integers(0,273,size=(10000,273));contrasts=[]
    for a,b in pairs:
        diff=np.stack(vectors[a])-np.stack(vectors[b]);mean=diff.mean(0);contrasts.append({'candidate':a,'reference':b,'mean_hold_delta':float(mean.mean()),'per_seed_delta':diff.mean(1).tolist(),'conditional_95pct_interval':np.quantile(mean[indices].mean(1),[.025,.975]).tolist()})
    summary={'aggregate':aggregate,'seed_results':results,'contrasts':contrasts,'selected_with_off':selected,'primary_contrast':frozen['primary_contrast'],'models':len(results),'feature_receipt_sha256':frozen['feature_receipt_sha256'],'freeze_sha256':base.sha(out/'freeze.json'),'prediction_manifest_sha256':base.sha(out/'prediction_manifest.json'),'qualification':'three fixed optimization seeds; paired perturbation bootstrap conditional on models; repeatedly used developmental HOLD; no selection adjusted claim','promoted':False}
    base.save_json(out/'summary.json',summary);base.log('CONTEXT_COMPARISON_SUMMARY',{k:v for k,v in summary.items() if k!='seed_results'})


def verify(out):
    frozen,data,hold=check_frozen(out);selfdata,contexts,stats,widths,rows,ids,feature_receipt=standardized(data,hold);y=g.target(data);count=0
    for cfg in CONFIGS:
        pack=pack_original(data,hold,rows) if cfg['cached'] else g.descriptors(g.regression(selfdata[cfg['source']],contexts.get(cfg['graph']),y,widths,cfg['penalty_multiplier']),rows)
        with np.load(out/(cfg['name']+'_family64.npz')) as z:
            for k,v in pack.items():np.testing.assert_array_equal(v,z[k])
        count+=1
    del selfdata,contexts;gc.collect();truth=prior.truth_hold(data,hold);active=None
    for r in frozen['records']:
        if active!=r['name']:d=g.make_tensors(data,hold,Path(r['family_path']));active=r['name']
        model=g.load_model(r);prediction=prior.predict(model,d,'hold',r['policy'],0.,False).cpu().numpy();folder=out/str(r['seed']);name=r['name']
        with np.load(folder/(name+'_prediction.npz')) as z:np.testing.assert_array_equal(prediction,z['prediction'])
        with np.load(folder/(name+'_hold_scores.npz')) as z:np.testing.assert_allclose(prior.corr64(prediction,truth),z['scores'],rtol=0,atol=5e-7)
    summary=read(out/'summary.json');text=['# Cloud-backed graph-universe comparison','',f"Run {os.environ.get('GITHUB_RUN_ID')}; commit {os.environ.get('GITHUB_SHA')}.",'','Both structural arms use identical full-universe feature files and differ only in allowed graph context. Intrinsic GF and CORUM target rows replay exactly; graph-derived PPI/PPR features have an explicit rebuild control.','', '| Configuration | rho | Mean TUNE | Canonical HOLD | Mean HOLD |','|---|---:|---:|---:|---:|']
    for r in summary['aggregate']:text.append(f"| {r['name']} | {r['penalty_multiplier']} | {r['mean_tune']:.9f} | {r['canonical_hold']:.9f} | {r['mean_hold']:.9f} |")
    text+=['','Primary fixed-penalty structural comparison: expanded_p16p0 versus restricted_p16p0.','TUNE-selected with rebuilt context-off eligible: '+json.dumps(summary['selected_with_off']), '','Original external source runs, corrected APID inputs, exact fixed feature columns and named CORUM complexes are retained with their byte identities. Added UniProt annotations are a separately pinned snapshot generated by the recorded seven-field query recipe; they are not falsely identified as historical cloud responses.','', 'All models use the full FIT donor bank, original donor-KL target, 90 updates, paired seeds, frozen response basis and unchanged predicted-control gene shift. The canonical historical HOLD must reproduce 0.5707383155822754.','', 'HOLD is the repeatedly used developmental benchmark, not a new untouched test set. No model was promoted.','',f'{count} identity packs reconstructed exactly; {len(frozen["records"])} checkpoint predictions replayed exactly; independent NumPy float64 scores checked.']
    (out/'report.md').write_text('\n'.join(text)+'\n');base.save_json(out/'verified_receipt.json',{'status':'verified','identity_packs_reconstructed':count,'models_replayed':len(frozen['records']),'identity_and_prediction_arrays_exact':True,'independent_numpy_float64_scoring':True,'intrinsic_target_rows_exact':feature_receipt['intrinsic_target_rows_exact'],'summary_sha256':base.sha(out/'summary.json'),'feature_receipt_sha256':base.sha(FEATURES/'feature_receipt.json'),'code':code(),'promoted':False});base.log('CLOUD_NODE_UNIVERSE_VERIFIED',read(out/'verified_receipt.json'))


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','train','predict','score','verify'));p.add_argument('--output',required=True,type=Path);a=p.parse_args();globals()[a.phase](a.output)


if __name__=='__main__':main()
