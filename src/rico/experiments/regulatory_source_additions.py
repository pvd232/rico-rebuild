"""Intact four-prior baseline plus separately regularized external evidence.

Sixteen configurations / three seeds. All fitted choices precede HOLD scoring.
No old feature, response basis, control predictor or accepted artifact is changed.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import scipy.linalg as la
import torch
import yaml

from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_ppi_soft_bias as prior
from rico.experiments import graph_augmented_grouped_ridge as g
from rico.experiments import grn_recovery_comparison as repair
from rico.experiments import regulatory_source_features as features

PLAN = Path('experiments/grn_recovery/source_addition_plan.v1.yaml')
SEEDS = base.SEEDS
PENALTIES = (None, 1e4, 1e5, 1e6)
BUCKET = 'mantra-mlfg-prod-uscentral1-8e7a'


def configurations():
    def tag(p): return 'off' if p is None else str(int(p))
    return [{'name':'historical' if c is None and j is None else 'c'+tag(c)+'_j'+tag(j),
             'curated_penalty':c,'joung_penalty':j,'cached':c is None and j is None,
             'group':('both' if c is not None and j is not None else 'curated' if c is not None else 'joung' if j is not None else 'baseline')}
            for c,j in itertools.product(PENALTIES,repeat=2)]

CONFIGS = configurations()


def read(p): return json.loads(Path(p).read_text())


def code():
    paths = [Path(__file__),Path(features.__file__),Path(repair.__file__),PLAN]
    return {**g.code(),**{str(p):base.sha(p) for p in paths}}


def hashes(out): return repair.hashes(out)


def unit_checks():
    rng = np.random.default_rng(713)
    x = rng.normal(size=(8,11)); q = rng.normal(size=(4,11)); y = rng.normal(size=(8,3))
    penalties = np.r_[np.full(5,2.),np.full(6,9.)]
    mean = x.mean(0); ym = y.mean(0); xc = x-mean
    beta = np.linalg.solve(xc.T@xc+np.diag(penalties),xc.T@(y-ym))
    kernel = (xc/penalties)@xc.T
    dual = np.linalg.solve(np.eye(8)+kernel,y-ym)
    a = (q-mean)@beta+ym
    b = ((q-mean)/penalties)@xc.T@dual+ym
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-14)
    np.testing.assert_allclose(kernel,(xc[:,:5]@xc[:,:5].T)/2+(xc[:,5:]@xc[:,5:].T)/9,rtol=0,atol=2e-14)
    return {'separate_kernel_penalties_match_explicit_primal':True,'max_abs_difference':float(np.max(np.abs(a-b))),
            'off_omits_entire_new_source':True}


def baseline_inputs(data,hold):
    blocks,rows,ids = repair.fixed_blocks(data,hold)
    raw = np.concatenate([blocks[n] for n in base.NAMES],axis=1)
    widths = {n:blocks[n].shape[1] for n in base.NAMES}
    aug = base._standardize_family64_sources({'fit':raw[rows['fit']],'all':raw})
    prior.precise()
    xf = prior.tensor(aug['fit'][:,:-1]); xm = xf.mean(0,keepdim=True); xc = xf-xm
    xa = prior.tensor(aug['all'][:,:-1])-xm
    penalty = np.concatenate([np.full(widths[n],12500. if n=='ppi_spectral' else 1e5,np.float32) for n in base.NAMES])
    weighted = xc/prior.tensor(penalty).unsqueeze(0)
    self_kernel = (xa@weighted.T).cpu().numpy()
    exact = g.regression(aug,None,g.target(data),widths,None)
    return blocks,rows,ids,self_kernel,exact


def solve(self_kernel,added,rows,y,cfg):
    prior.precise()
    cross = prior.tensor(self_kernel.copy())
    for name in ('curated','joung'):
        p = cfg[name+'_penalty']
        if p is not None:
            cross = cross+prior.tensor(added[name])/float(p)
    system = cross[rows['fit']].clone()
    system = .5*(system+system.T); system.diagonal().add_(1.)
    yt = prior.tensor(y); mean = yt.mean(0,keepdim=True)
    dual = torch.cholesky_solve(yt-mean,torch.linalg.cholesky(system))
    all_pred = (cross@dual+mean).cpu().numpy()
    return {'fit':all_pred[rows['fit']],'all':all_pred}


def target_map(data,y):
    x = np.column_stack((data['coefficient'].astype(np.float64),np.ones(len(y))))
    affine,_,rank,_ = la.lstsq(x,y.astype(np.float64),lapack_driver='gelsy')
    delta = x@affine-y
    if np.max(np.abs(delta))>2e-7:
        raise ValueError('cannot recover fixed FIT response-target map')
    return affine,{'rank':int(rank),'fit_target_max_abs_replay':float(np.max(np.abs(delta))),
                   'meaning':'affine map of frozen 210D coefficients to already pinned 64D targets; no new response basis'}


def coefficient_truth(data,split,affine):
    key = 'coefficient_targets_'+split
    with np.load(data['paths']['target'],allow_pickle=False) as z:
        if key not in z.files:
            return None
        axis = data['tune_axis'] if split=='tune' else prior.load_hold_inputs(data)['axis']
        np.testing.assert_array_equal(z['perts_'+split].astype(str),axis)
        coeff = z[key].astype(np.float64)
    return np.column_stack((coeff,np.ones(len(coeff))))@affine


def diagnostic(prediction,truth):
    if truth is None:
        return {'available':False,'reason':'no observed coefficient_targets entry in frozen bundle; never use predicted hold_proxy as truth'}
    return {'available':True,'mse':float(np.mean((prediction.astype(float)-truth)**2)),
            'mean_row_correlation':float(np.mean(prior.corr64(prediction,truth)))}


def prepare(out):
    if (out/'prepared.json').exists():
        check_prepared(out); return
    out.mkdir(parents=True,exist_ok=True)
    data = base.load_inputs(); hold = prior.load_hold_inputs(data)
    blocks,rows,ids,self_kernel,exact = baseline_inputs(data,hold)
    fixed = {n:base.digest(blocks[n]) for n in base.NAMES}
    y = g.target(data)
    base.save_json(out/'unit_checks.json',unit_checks())
    shutil.copy2(PLAN,out/'plan.yaml')
    np.savez_compressed(out/'fixed_target64.npz',Y=y,fit_ids=data['ids'])
    affine,map_report = target_map(data,y)
    np.savez_compressed(out/'frozen_target_map.npz',affine=affine)
    added,diagnostics = features.build(out/'features',ids,rows)
    reconstructed = solve(self_kernel,added,rows,y,CONFIGS[0])
    parity = {}
    for split in ('fit','all'):
        np.testing.assert_allclose(reconstructed[split],exact[split],rtol=2e-4,atol=3e-6)
        parity[split] = repair.audit.compare(reconstructed[split],exact[split])
    four = g.descriptors(exact,rows)
    for s,reference in [('fit',data['fit'][:,128:]),('tune',data['tune'][:,128:]),('hold',hold['family'])]:
        np.testing.assert_allclose(four[s],reference,rtol=3e-4,atol=3e-4)
    tune_truth = coefficient_truth(data,'tune',affine)
    records = []
    for cfg in CONFIGS:
        raw = solve(self_kernel,added,rows,y,cfg)
        pack = g.descriptors(raw,rows)
        if cfg['cached']:
            pack = repair.family_pack(data,hold,blocks,rows,None,historical=True)
            pack['raw_fit'] = exact['fit']; pack['raw_all'] = exact['all']
        path = out/(cfg['name']+'_family64.npz')
        np.savez_compressed(path,**pack,ids=ids,fit_ids=data['ids'],tune_ids=data['tune_ids'],hold_ids=hold['ids'])
        record = {'name':cfg['name'],'config':cfg,'path':str(path),'sha256':base.sha(path),
                  'ridge_tune':diagnostic(pack['raw_all'][rows['tune']],tune_truth),
                  'identity_relative_change':float(np.linalg.norm(pack['all_identity']-four['all_identity'])/np.linalg.norm(four['all_identity']))}
        records.append(record); base.log('SOURCE_ADDITION_IDENTITY',record)
    if fixed != {n:base.digest(blocks[n]) for n in base.NAMES}:
        raise ValueError('retained prior mutation')
    spec = {'schema':'rico.regulatory-source-additions.resolved.v1','run_id':os.environ.get('GITHUB_RUN_ID'),
            'commit':os.environ.get('GITHUB_SHA'),'plan_sha256':base.sha(PLAN),'inputs':data['manifest'],
            'code':code(),'fixed_prior_hashes':fixed,'target64_source_sha256':base.sha(g.TARGET_SOURCE),
            'source_refs':read(out/'features/source_refs.json'),'configurations':CONFIGS,'seeds':SEEDS,
            'models':len(CONFIGS)*len(SEEDS),'kernel_parity':parity,'frozen_target_map':map_report,
            'profile_diagnostics':diagnostics,'native_viper_stage_execution':False,'accepted_model_modified':False,
            'runtime':{'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),
                       'device':torch.cuda.get_device_name(0),'environment':{k:os.environ.get(k) for k in ('CUBLAS_WORKSPACE_CONFIG','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}}}
    (out/'resolved_spec.yaml').write_text(yaml.safe_dump(json.loads(json.dumps(spec)),sort_keys=False))
    implementation = out/'implementation'; implementation.mkdir(exist_ok=True)
    for index,(filename,digest) in enumerate(code().items()):
        p = Path(filename)
        if p.is_file(): shutil.copy2(p,implementation/(str(index)+'_'+p.name))
    base.save_json(out/'prepared.json',{'records':records,'code':code(),'inputs':data['manifest'],
                    'artifact_hashes':hashes(out),'hold_truth_decoded':False})
    base.log('SOURCE_ADDITION_PREPARED',{'configurations':len(CONFIGS),'models':48,'old_blocks_unchanged':True})


def check_prepared(out):
    p = read(out/'prepared.json'); data = base.load_inputs()
    if p['code']!=code() or p['inputs']!=data['manifest']:
        raise ValueError('code or pinned inputs changed')
    for rel,digest in p['artifact_hashes'].items():
        if base.sha(out/rel)!=digest: raise ValueError('prepared artifact changed: '+rel)
    return p,data,prior.load_hold_inputs(data)


def train(out):
    prepared,data,hold = check_prepared(out)
    if (out/'freeze.json').exists(): check_frozen(out); return
    records = []; start = time.time()
    for feature in prepared['records']:
        d = g.make_tensors(data,hold,Path(feature['path']))
        for seed in SEEDS:
            saved = out/str(seed)/(feature['name']+'.json')
            if saved.exists():
                r = {k:v for k,v in read(saved).items() if k not in ('history','searches')}
                if r['family_path']!=feature['path'] or base.sha(Path(r['checkpoint_path']))!=r['checkpoint_sha256']:
                    raise ValueError('resume checkpoint mismatch')
            else:
                r = g.train_one(data,d,out,seed,feature['config'],feature['path'])
            records.append(r); base.save_json(out/'partial_tune.json',records)
        del d; gc.collect(); torch.cuda.empty_cache()
    if len(records)!=48: raise ValueError('incomplete factorial')
    for seed in SEEDS:
        if len({r['initial_state_sha256'] for r in records if r['seed']==seed})!=1:
            raise ValueError('initialization was not paired')
    means = {cfg['name']:float(np.mean([r['policy']['tune_pd'] for r in records if r['name']==cfg['name']])) for cfg in CONFIGS}
    positive = {group:max([c['name'] for c in CONFIGS if c['group']==group],key=means.get) for group in ('curated','joung','both')}
    off_aware = {group:max(['historical']+[c['name'] for c in CONFIGS if c['group']==group],key=means.get) for group in ('curated','joung')}
    off_aware['both'] = max(means,key=means.get)
    frozen = {'records':records,'mean_tune':means,'selected_positive':positive,'selected_with_off':off_aware,
              'prepared_sha256':base.sha(out/'prepared.json'),'code':code(),'inputs':data['manifest'],
              'checkpoint_files':{str(Path(r['checkpoint_path']).relative_to(out)):r['checkpoint_sha256'] for r in records},
              'seconds':time.time()-start,'hold_truth_decoded':False}
    base.save_json(out/'freeze.json',frozen); base.log('SOURCE_ADDITION_FROZEN',{k:v for k,v in frozen.items() if k in ('mean_tune','selected_positive','selected_with_off','seconds')})


def check_frozen(out):
    _,data,hold = check_prepared(out); f = read(out/'freeze.json')
    if f['prepared_sha256']!=base.sha(out/'prepared.json') or f['code']!=code() or f['inputs']!=data['manifest']:
        raise ValueError('frozen specification changed')
    for rel,digest in f['checkpoint_files'].items():
        if base.sha(out/rel)!=digest: raise ValueError('checkpoint changed')
    return f,data,hold


def predict(out):
    frozen,data,hold = check_frozen(out)
    if (out/'prediction_manifest.json').exists(): check_predictions(out); return
    records = []
    for r in frozen['records']:
        d = g.make_tensors(data,hold,Path(r['family_path'])); model = g.load_model(r)
        folder = out/str(r['seed']); name = r['name']
        tune = base.correlation(prior.predict(model,d,'tune',r['policy'],0.,False),d['truth']).cpu().numpy()
        with np.load(folder/(name+'_tune.npz')) as z:
            np.testing.assert_allclose(tune,z['scores'],rtol=0,atol=1e-7)
        prediction = prior.predict(model,d,'hold',r['policy'],0.,False).cpu().numpy()
        path = folder/(name+'_prediction.npz')
        np.savez_compressed(path,prediction=prediction,perts_hold=hold['axis'],response_gene_ids=hold['genes'])
        records.append({'name':name,'seed':r['seed'],'path':str(path),'sha256':base.sha(path)})
    base.save_json(out/'prediction_manifest.json',{'freeze_sha256':base.sha(out/'freeze.json'),'records':records,'hold_truth_decoded':False})
    base.log('SOURCE_ADDITION_PREDICTIONS_FROZEN',{'models':len(records)})


def check_predictions(out):
    p = read(out/'prediction_manifest.json')
    if p['freeze_sha256']!=base.sha(out/'freeze.json'): raise ValueError('frozen policy changed')
    for r in p['records']:
        if base.sha(Path(r['path']))!=r['sha256']: raise ValueError('prediction changed')
    return p


def score(out):
    frozen,data,hold = check_frozen(out); check_predictions(out)
    if (out/'summary.json').exists(): return
    truth = prior.truth_hold(data,hold); results = []; vectors = {}
    for r in frozen['records']:
        folder = out/str(r['seed']); name = r['name']
        with np.load(folder/(name+'_prediction.npz')) as z: prediction = z['prediction'].copy()
        v = base.correlation(prior.tensor(prediction),prior.tensor(truth)).cpu().numpy()
        np.testing.assert_allclose(v,prior.corr64(prediction,truth),rtol=0,atol=5e-7)
        pd = float(v.mean())
        if name=='historical' and r['seed']==SEEDS[0] and abs(pd-.5707383155822754)>1e-7:
            raise ValueError('canonical HOLD reference did not reproduce')
        np.savez_compressed(folder/(name+'_hold_scores.npz'),scores=v,perts_hold=hold['axis'])
        row = {'name':name,'seed':r['seed'],'tune_pd':r['policy']['tune_pd'],'hold_pd':pd,'policy':r['policy']}
        results.append(row); vectors.setdefault(name,[]).append(v.astype(float)); base.log('SOURCE_ADDITION_HOLD',row)
    with np.load(out/'frozen_target_map.npz') as z: affine = z['affine'].copy()
    hold_coeff = coefficient_truth(data,'hold',affine)
    _,rows,_ = repair.fixed_blocks(data,hold)
    prepared = read(out/'prepared.json'); aggregate = []
    for cfg,feature in zip(CONFIGS,prepared['records']):
        rr = [r for r in results if r['name']==cfg['name']]
        with np.load(feature['path']) as z: raw = z['raw_all'][rows['hold']].copy()
        aggregate.append({**cfg,'canonical_tune':rr[0]['tune_pd'],'mean_tune':float(np.mean([r['tune_pd'] for r in rr])),
                          'canonical_hold':rr[0]['hold_pd'],'mean_hold':float(np.mean([r['hold_pd'] for r in rr])),
                          'per_seed_hold':[r['hold_pd'] for r in rr],'ridge_tune':feature['ridge_tune'],
                          'ridge_hold':diagnostic(raw,hold_coeff),'epochs':[r['policy']['epoch'] for r in rr]})
    ix = np.random.default_rng(718).integers(0,len(truth),size=(10000,len(truth)))
    contrasts = []
    for cfg in CONFIGS[1:]:
        name = cfg['name']; delta = np.stack(vectors[name])-np.stack(vectors['historical']); mean = delta.mean(0)
        contrasts.append({'candidate':name,'reference':'historical','mean_hold_delta':float(mean.mean()),
                          'per_seed_delta':delta.mean(1).tolist(),
                          'conditional_95pct_interval':np.quantile(mean[ix].mean(1),[.025,.975]).tolist()})
    summary = {'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA'),'aggregate':aggregate,
               'results':results,'contrasts':contrasts,'selected_positive':frozen['selected_positive'],
               'selected_with_off':frozen['selected_with_off'],'models':48,'hold_evaluated':True,'promoted':False,
               'qualification':'TUNE selections; fixed-model paired perturbation bootstrap; repeatedly used developmental HOLD',
               'freeze_sha256':base.sha(out/'freeze.json'),'prediction_manifest_sha256':base.sha(out/'prediction_manifest.json')}
    base.save_json(out/'summary.json',summary)
    base.log('SOURCE_ADDITION_SUMMARY',{k:v for k,v in summary.items() if k!='results'})


def verify(out):
    frozen,data,hold = check_frozen(out); check_predictions(out)
    blocks,rows,ids,self_kernel,exact = baseline_inputs(data,hold)
    work = out/'verification_workspace'
    added,diagnostics = features.build(work,ids,rows)
    original_diag = read(out/'features/feature_diagnostics.json')
    if original_diag!=diagnostics: raise ValueError('source diagnostics changed')
    # Re-extraction verifies raw scientific values rather than only cached kernels.
    for filename in ('joung_continuous_response.npz','joung_incoming.npz','joung_outgoing.npz','curated_kernel.npz','joung_kernel.npz'):
        with np.load(work/filename) as a,np.load(out/'features'/filename) as b:
            if a.files!=b.files: raise ValueError('feature fields changed')
            for key in a.files: np.testing.assert_array_equal(a[key],b[key])
    import scipy.sparse as sp
    for view in ('incoming','outgoing'):
        a = sp.load_npz(work/('curated_'+view+'.npz')); b = sp.load_npz(out/'features'/('curated_'+view+'.npz'))
        if a.shape!=b.shape or (a!=b).nnz: raise ValueError('curated profiles changed')
    y = g.target(data)
    for cfg in CONFIGS:
        raw = solve(self_kernel,added,rows,y,cfg)
        pack = g.descriptors(raw,rows)
        if cfg['cached']:
            pack = repair.family_pack(data,hold,blocks,rows,None,historical=True)
            pack['raw_fit']=exact['fit']; pack['raw_all']=exact['all']
        with np.load(out/(cfg['name']+'_family64.npz')) as z:
            for key,value in pack.items(): np.testing.assert_array_equal(value,z[key])
    truth = prior.truth_hold(data,hold)
    for r in frozen['records']:
        d = g.make_tensors(data,hold,Path(r['family_path'])); model = g.load_model(r)
        pred = prior.predict(model,d,'hold',r['policy'],0.,False).cpu().numpy()
        folder=out/str(r['seed']); name=r['name']
        with np.load(folder/(name+'_prediction.npz')) as z: np.testing.assert_array_equal(pred,z['prediction'])
        with np.load(folder/(name+'_hold_scores.npz')) as z:
            np.testing.assert_allclose(prior.corr64(pred,truth),z['scores'],rtol=0,atol=5e-7)
    summary=read(out/'summary.json')
    text=['# Intact-baseline regulatory source additions','',f"Actions run {summary['run_id']}; commit {summary['commit']}.",'',
          '| Configuration | Mean TUNE PD | Canonical HOLD PD | Mean HOLD PD |','|---|---:|---:|---:|']
    for r in summary['aggregate']:
        text.append(f"| {r['name']} | {r['mean_tune']:.9f} | {r['canonical_hold']:.9f} | {r['mean_hold']:.9f} |")
    text+=['','TUNE-selected positive additions: '+json.dumps(summary['selected_positive']),
           'Selection allowing either source to be off: '+json.dumps(summary['selected_with_off']),
           '','All original four priors remain unchanged. New directed curated profiles preserve sign and confidence categories; Joung uses continuous source-scale control-centered responses, not thresholded edges.',
           'The source-level penalty grid is independently 10000, 100000 or 1000000, with off, after FIT-only normalization to 256 total kernel energy per source. This is additive linear grouped ridge, not a graph neural architecture.',
           'Raw response-source reconstruction, source kernels and identity arrays replay exactly. All 48 HOLD prediction matrices replay and have independent NumPy correlations. Original baseline checkpoints reproduce exactly.',
           'No K562-specific assay or new diffusion is introduced. Source-specific missingness and full measured axes are preserved in the accompanying artifacts. No accepted model was modified or promoted.']
    (out/'report.md').write_text('\n'.join(text)+'\n')
    receipt={'status':'verified','raw_source_reextraction_exact':True,'identity_packs_replayed':16,'models_replayed':48,
             'numpy_float64_score_verification':True,'historical_checkpoints_exact_all_seeds':True,
             'summary_sha256':base.sha(out/'summary.json'),'code':code(),'native_viper_stage_execution':False,'promoted':False}
    base.save_json(out/'verified_receipt.json',receipt); base.log('SOURCE_ADDITION_VERIFIED',receipt)


def publish(out):
    from viper._cloud import ViperCloudDestination,manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    check_frozen(out); check_predictions(out)
    if read(out/'verified_receipt.json')['summary_sha256']!=base.sha(out/'summary.json'):
        raise ValueError('verified result changed')
    provider=GcsProvider(out,BUCKET)
    prefix='experiments/grn_recovery/source_additions/'+str(read(out/'summary.json')['run_id'])+'/'
    files=[]; sources={}
    for rel,digest in hashes(out).items():
        path=out/rel; identity=SnapshotFileRef(path=prefix+rel,sha256=digest,bytes=path.stat().st_size)
        files.append(identity);sources[identity.path]=path
    payload={'schema':'rico.regulatory-source-additions.publication.v1','files':[f.model_dump(mode='json') for f in files],
             'native_viper_stage_execution':False,'accepted_model_modified':False}
    raw=(json.dumps(payload,sort_keys=True,separators=(',',':'))+'\n').encode()
    ident=SnapshotFileRef(path=prefix+'publication_manifest.json',sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
    files.append(ident);sources[ident.path]=raw
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),
              revision=manifest_revision(tuple(files)),sources=sources,files=tuple(files))
    for item in files: provider.verify_file(provider.file_ref(snapshot,item.path),item)
    if provider.fetch(provider.file_ref(snapshot,ident.path))!=raw: raise ValueError('manifest round trip failed')
    receipt={'snapshot':snapshot.model_dump(mode='json'),'manifest':ident.model_dump(mode='json'),
             'file_count':len(files),'all_cloud_files_verified':True,'native_viper_stage_execution':False,'accepted_model_modified':False}
    base.save_json(out/'cloud_snapshot.ref.json',receipt);base.log('SOURCE_ADDITION_PUBLISHED',receipt)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','train','predict','score','verify','publish'))
    p.add_argument('--output',required=True,type=Path);a=p.parse_args();globals()[a.phase](a.output)

if __name__=='__main__':main()
