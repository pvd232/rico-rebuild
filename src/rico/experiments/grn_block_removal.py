"""Delete GRN-source columns before ridge; retrain the unchanged asymmetric adapter.

This is a six-model, fixed-recipe ablation. Frozen control/response artifacts are
not refitted. Standalone execution is recorded honestly in immutable provenance.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch
import yaml

from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_ppi_soft_bias as prior
from rico.experiments import graph_augmented_grouped_ridge as g
from rico.experiments import grn_recovery_comparison as previous

PLAN = Path('experiments/grn_recovery/drop_grn_plan.v1.yaml')
PARENT = base.EXP / 'grn_recovery_comparison/36109862564'
PARENT_SUMMARY_SHA = '6e2504b03a6dc6b6e5d490d613ef476f7d33f8b80f7b9729c7b14b1a63e6c583'
KEEP = ('gene_family', 'ppi_spectral', 'corum')
ARMS = ('historical', 'no_grn')
SEEDS = base.SEEDS
BUCKET = 'mantra-mlfg-prod-uscentral1-8e7a'


def read(path):
    return json.loads(Path(path).read_text())


def code():
    return {**g.code(), str(Path(previous.__file__)): base.sha(Path(previous.__file__)),
            str(Path(__file__)): base.sha(Path(__file__)), str(PLAN): base.sha(PLAN)}


def compare(a, b):
    delta = a.astype(np.float64) - b.astype(np.float64)
    return {'exact': bool(np.array_equal(a, b)), 'max_abs': float(np.abs(delta).max()),
            'rmse': float(np.sqrt(np.mean(delta ** 2))),
            'relative_frobenius': float(np.linalg.norm(delta) / max(np.linalg.norm(b.astype(float)), 1e-30))}


def fit_retained(retained, rows, target):
    """Only retained blocks enter this function; no hidden GRN fallback exists."""
    if tuple(retained) != KEEP:
        raise ValueError('retained prior order mismatch')
    prior.precise()
    raw = np.concatenate([retained[name] for name in KEEP], axis=1)
    widths = {name: retained[name].shape[1] for name in KEEP}
    if not np.isfinite(raw).all():
        raise ValueError('nonfinite input features')
    augmented = base._standardize_family64_sources({'fit': raw[rows['fit']], 'all': raw})
    config = base.Family64Config(source_names=KEEP,
        penalties={name: .125 if name == 'ppi_spectral' else 1. for name in KEEP},
        ridge_scale=100000., dimensions=64, target_mode='direct_whiten_svd64',
        refit_scope='fit_only', compute_device='cuda')
    prediction = base._grouped_ridge_predictions(augmented, {'fit': target}, widths, config)
    pack = g.descriptors(prediction, rows)
    mean = raw[rows['fit']].mean(0, keepdims=True)
    std = raw[rows['fit']].std(0, keepdims=True)
    stats = {'source_mean': mean, 'source_std': std, 'source_scale': np.where(std > 1e-6, std, 1.),
             'output_mean': prediction['fit'].mean(0, keepdims=True),
             'output_scale': np.maximum(prediction['fit'].std(0, keepdims=True), 1e-6)}
    return pack, augmented, widths, stats


def prepare(out):
    if (out / 'prepared.json').exists():
        check(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    data = base.load_inputs(); hold = prior.load_hold_inputs(data)
    blocks, rows, ids = previous.fixed_blocks(data, hold)
    block_hashes = {name: base.digest(value) for name, value in blocks.items()}
    if base.sha(PARENT / 'summary.json') != PARENT_SUMMARY_SHA:
        raise ValueError('parent experiment summary changed')
    parent_spec = yaml.safe_load((PARENT / 'resolved_spec.yaml').read_text())
    if parent_spec['inputs'] != data['manifest'] or parent_spec['ridge_target64_sha256'] != base.sha(g.TARGET_SOURCE):
        raise ValueError('not the same frozen priors and target as the completed repair comparison')
    source_dir = out / 'source_provenance'; source_dir.mkdir(exist_ok=True)
    for source in (PARENT / 'resolved_spec.yaml', PARENT / 'features/source_contract.json', PARENT / 'cloud_snapshot.ref.json'):
        shutil.copy2(source, source_dir / source.name)
    shutil.copy2(PLAN, out / 'execution_plan.yaml')
    shutil.copy2(Path(__file__), out / 'execution_implementation.py')
    target = g.target(data)
    np.savez_compressed(out / 'target64.npz', target64=target, ids=data['ids'])
    historical = previous.family_pack(data, hold, blocks, rows, None, historical=True)
    refit = previous.family_pack(data, hold, blocks, rows, blocks['grn_ppr_src'])
    checks = {'four_prior_refit_vs_cached': {}}
    for split in ('fit', 'tune', 'hold'):
        np.testing.assert_allclose(refit[split], historical[split], rtol=3e-4, atol=3e-4)
        checks['four_prior_refit_vs_cached'][split] = compare(refit[split], historical[split])
    retained = {name: blocks[name] for name in KEEP}
    no_grn, aug, widths, stats = fit_retained(retained, rows, target)
    # Omission must leave every retained column's scaling and penalty unchanged.
    full_raw = np.concatenate([blocks[name] for name in base.NAMES], axis=1)
    full_aug = base._standardize_family64_sources({'fit': full_raw[rows['fit']], 'all': full_raw})
    retained_columns = []; cursor = 0; omitted_slice = None
    for name in base.NAMES:
        end = cursor + blocks[name].shape[1]
        if name in KEEP:
            retained_columns.extend(range(cursor, end))
        else:
            omitted_slice = slice(cursor, end)
        cursor = end
    if omitted_slice is None or len(retained_columns) != sum(widths.values()):
        raise ValueError('invalid deletion axis')
    for split in ('fit', 'all'):
        np.testing.assert_allclose(aug[split][:, :-1], full_aug[split][:, retained_columns], rtol=0, atol=1e-6)
    # Algebraic control only: a zeroed block and a physically removed block must
    # agree within the known float32 dual-solver arithmetic tolerance.
    for value in full_aug.values():
        value[:, omitted_slice] = 0
    full_widths = {name: blocks[name].shape[1] for name in base.NAMES}
    zero_prediction = g.regression(full_aug, None, target, full_widths, None)
    zero_pack = g.descriptors(zero_prediction, rows)
    checks['zero_block_vs_removed'] = {}
    for split in ('fit', 'tune', 'hold'):
        np.testing.assert_allclose(no_grn[split], zero_pack[split], rtol=3e-4, atol=3e-4)
        checks['zero_block_vs_removed'][split] = compare(no_grn[split], zero_pack[split])
    checks.update(source_names=list(KEEP), retained_widths=widths,
        removed_width=int(blocks['grn_ppr_src'].shape[1]), raw_width_before=int(full_raw.shape[1]),
        raw_width_after=int(sum(widths.values())), retained_scaling_unchanged=True,
        remaining_penalties_unchanged=True, no_response_basis_recomputed=True)
    np.savez_compressed(out / 'no_grn_normalizers.npz', **stats)
    records = []; diagnostics = {}
    for name, pack in [('historical', historical), ('no_grn', no_grn)]:
        for value in pack.values():
            if not np.isfinite(value).all():
                raise ValueError('nonfinite identity')
        path = out / (name + '_family64.npz')
        np.savez_compressed(path, **pack, ids=ids, fit_ids=data['ids'], tune_ids=data['tune_ids'], hold_ids=hold['ids'])
        records.append({'name': name, 'path': str(path), 'sha256': base.sha(path),
                        'config': {'name': name, 'cached': name == 'historical'}})
        diagnostics[name] = {split: compare(pack[split], historical[split]) for split in ('fit','tune','hold','all_identity')}
    if block_hashes != {name: base.digest(value) for name, value in blocks.items()}:
        raise ValueError('raw prior mutated')
    base.save_json(out / 'checks.json', checks)
    base.save_json(out / 'identity_diagnostics.json', diagnostics)
    spec = {'schema': 'rico.grn-block-removal.resolved.v1', 'run_id': os.environ.get('GITHUB_RUN_ID'),
        'commit': os.environ.get('GITHUB_SHA'), 'plan_sha256': base.sha(PLAN), 'code': code(),
        'inputs': data['manifest'], 'prior_array_hashes': block_hashes, 'target64_sha256': base.sha(g.TARGET_SOURCE),
        'parent_summary_sha256': PARENT_SUMMARY_SHA, 'arms': list(ARMS), 'seeds': list(SEEDS), 'models': 6,
        'removed_from_identity': 'grn_ppr_src', 'remaining_source_names': list(KEEP), 'checks': checks,
        'scope': 'identity block deletion only; upstream control and response artifacts frozen',
        'runtime': {'python': platform.python_version(), 'numpy': str(np.__version__), 'torch': str(torch.__version__),
            'cuda': str(torch.version.cuda), 'device': torch.cuda.get_device_name(0),
            'environment': {key: os.environ.get(key) for key in ('CUBLAS_WORKSPACE_CONFIG','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}},
        'native_viper_stage_execution': False, 'accepted_artifacts_modified': False}
    (out / 'resolved_spec.yaml').write_text(yaml.safe_dump(json.loads(json.dumps(spec)), sort_keys=False))
    base.save_json(out / 'prepared.json', {'records': records, 'code': code(), 'inputs': data['manifest'],
        'target64_sha256': base.sha(g.TARGET_SOURCE), 'artifact_hashes': previous.hashes(out), 'hold_truth_arrays_decoded': 0})
    base.log('DROP_GRN_PREPARED', {'models': 6, 'checks': checks, 'identity_change': diagnostics['no_grn']})


def check(out, frozen=False):
    prepared = read(out / 'prepared.json'); data = base.load_inputs()
    if prepared['code'] != code() or prepared['inputs'] != data['manifest'] or prepared['target64_sha256'] != base.sha(g.TARGET_SOURCE):
        raise ValueError('source or code drift')
    for rel, digest in prepared['artifact_hashes'].items():
        if base.sha(out / rel) != digest:
            raise ValueError('prepared artifact changed: ' + rel)
    if not frozen:
        return prepared, data, prior.load_hold_inputs(data)
    state = read(out / 'freeze.json')
    if state['prepared_sha256'] != base.sha(out / 'prepared.json'):
        raise ValueError('prepared contract changed')
    for record in state['records']:
        if base.sha(Path(record['checkpoint_path'])) != record['checkpoint_sha256']:
            raise ValueError('checkpoint changed')
    return state, data, prior.load_hold_inputs(data)


def train(out):
    prepared, data, hold = check(out)
    if (out / 'freeze.json').exists():
        check(out, True)
        return
    records = []; start = time.time()
    for feature in prepared['records']:
        tensors = g.make_tensors(data, hold, Path(feature['path']))
        for seed in SEEDS:
            saved = out / str(seed) / (feature['name'] + '.json')
            if saved.exists():
                record = {k:v for k,v in read(saved).items() if k not in ('history','searches')}
                if record['family_path'] != feature['path'] or base.sha(Path(record['checkpoint_path'])) != record['checkpoint_sha256']:
                    raise ValueError('resume checkpoint mismatch')
            else:
                record = g.train_one(data, tensors, out, seed, feature['config'], feature['path'])
            records.append(record)
            base.save_json(out / 'partial_tune.json', records)
    if len(records) != 6:
        raise ValueError('incomplete run')
    for seed in SEEDS:
        if len({r['initial_state_sha256'] for r in records if r['seed'] == seed}) != 1:
            raise ValueError('unpaired initialization')
    means = {name: float(np.mean([r['policy']['tune_pd'] for r in records if r['name']==name])) for name in ARMS}
    base.save_json(out / 'freeze.json', {'records': records, 'mean_tune': means,
        'tune_selected_arm': max(means, key=means.get), 'prepared_sha256': base.sha(out / 'prepared.json'),
        'seconds': time.time()-start, 'hold_truth_arrays_decoded': 0})
    base.log('DROP_GRN_FROZEN', {'models': len(records), 'mean_tune': means})


def check_predictions(out):
    manifest = read(out / 'prediction_manifest.json')
    if manifest['freeze_sha256'] != base.sha(out / 'freeze.json'):
        raise ValueError('prediction contract changed')
    for item in manifest['records']:
        if base.sha(Path(item['path'])) != item['sha256']:
            raise ValueError('prediction changed')


def predict(out):
    frozen, data, hold = check(out, True)
    if (out / 'prediction_manifest.json').exists():
        check_predictions(out)
        return
    records = []
    for r in frozen['records']:
        tensors = g.make_tensors(data, hold, Path(r['family_path'])); model = g.load_model(r)
        folder = out / str(r['seed']); name = r['name']
        tune_scores = base.correlation(prior.predict(model,tensors,'tune',r['policy'],0.,False),tensors['truth']).cpu().numpy()
        with np.load(folder / (name+'_tune.npz'), allow_pickle=False) as z:
            np.testing.assert_allclose(tune_scores,z['scores'],rtol=0,atol=1e-7)
        prediction = prior.predict(model,tensors,'hold',r['policy'],0.,False).cpu().numpy()
        path = folder / (name+'_prediction.npz')
        np.savez_compressed(path,prediction=prediction,perts_hold=hold['axis'],response_gene_ids=hold['genes'])
        records.append({'name':name,'seed':r['seed'],'path':str(path),'sha256':base.sha(path)})
    base.save_json(out/'prediction_manifest.json',{'freeze_sha256':base.sha(out/'freeze.json'),'records':records,'hold_truth_arrays_decoded':0})
    base.log('DROP_GRN_PREDICTED',{'models':len(records),'hold_truth_arrays_decoded':0})


def score(out):
    frozen,data,hold=check(out,True);check_predictions(out)
    if (out/'summary.json').exists():
        return
    truth=prior.truth_hold(data,hold);results=[];vectors={}
    for r in frozen['records']:
        folder=out/str(r['seed']);name=r['name']
        with np.load(folder/(name+'_prediction.npz'),allow_pickle=False) as z:
            prediction=z['prediction'].copy()
        scores=base.correlation(prior.tensor(prediction),prior.tensor(truth)).cpu().numpy()
        np.testing.assert_allclose(scores,prior.corr64(prediction,truth),rtol=0,atol=5e-7)
        pd=float(scores.mean())
        if name=='historical' and r['seed']==SEEDS[0] and abs(pd-.5707383155822754)>1e-7:
            raise ValueError('HOLD baseline drift')
        np.savez_compressed(folder/(name+'_hold_scores.npz'),scores=scores,perts_hold=hold['axis'])
        row={'name':name,'seed':r['seed'],'tune_pd':r['policy']['tune_pd'],'hold_pd':pd,'policy':r['policy']}
        results.append(row);vectors.setdefault(name,[]).append(scores.astype(float));base.log('DROP_GRN_HOLD',row)
    aggregate=[]
    for name in ARMS:
        rr=[r for r in results if r['name']==name]
        aggregate.append({'name':name,'canonical_tune':rr[0]['tune_pd'],'mean_tune':float(np.mean([r['tune_pd'] for r in rr])),
            'canonical_hold':rr[0]['hold_pd'],'mean_hold':float(np.mean([r['hold_pd'] for r in rr])),
            'per_seed_hold':[r['hold_pd'] for r in rr],'epochs':[r['policy']['epoch'] for r in rr]})
    delta=np.stack(vectors['no_grn'])-np.stack(vectors['historical']);mean=delta.mean(0)
    ix=np.random.default_rng(718).integers(0,len(truth),size=(10000,len(truth)))
    contrast={'candidate':'no_grn','reference':'historical','mean_hold_delta':float(mean.mean()),
        'per_seed_delta':delta.mean(1).tolist(),'conditional_95pct_interval':np.quantile(mean[ix].mean(1),[.025,.975]).tolist()}
    summary={'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA'),'models':6,
        'aggregate':aggregate,'seed_results':results,'contrast':contrast,'tune_selected_arm':frozen['tune_selected_arm'],
        'hold_evaluated':True,'promoted':False,'scope':'GRN-source removed only from identity; frozen upstream control/response pathways',
        'qualification':'paired perturbation bootstrap conditional on fixed models; repeatedly used developmental HOLD',
        'freeze_sha256':base.sha(out/'freeze.json'),'prediction_manifest_sha256':base.sha(out/'prediction_manifest.json')}
    base.save_json(out/'summary.json',summary);base.log('DROP_GRN_SUMMARY',{k:v for k,v in summary.items() if k!='seed_results'})


def verify(out):
    frozen,data,hold=check(out,True);check_predictions(out)
    blocks,rows,ids=previous.fixed_blocks(data,hold)
    rebuilt,_,widths,stats=fit_retained({n:blocks[n] for n in KEEP},rows,g.target(data))
    with np.load(out/'no_grn_family64.npz',allow_pickle=False) as z:
        for key,value in rebuilt.items():
            np.testing.assert_array_equal(value,z[key])
        np.testing.assert_array_equal(z['ids'],ids)
    with np.load(out/'no_grn_normalizers.npz',allow_pickle=False) as z:
        for key,value in stats.items():
            np.testing.assert_array_equal(value,z[key])
    truth=prior.truth_hold(data,hold)
    for r in frozen['records']:
        tensors=g.make_tensors(data,hold,Path(r['family_path']));model=g.load_model(r)
        prediction=prior.predict(model,tensors,'hold',r['policy'],0.,False).cpu().numpy()
        folder=out/str(r['seed']);name=r['name']
        with np.load(folder/(name+'_prediction.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(prediction,z['prediction'])
        with np.load(folder/(name+'_hold_scores.npz'),allow_pickle=False) as z:
            np.testing.assert_allclose(prior.corr64(prediction,truth),z['scores'],rtol=0,atol=5e-7)
    summary=read(out/'summary.json')
    receipt={'status':'verified','models_replayed':6,'all_prediction_arrays_exact':True,
        'no_grn_ridge_and_normalizers_rebuilt_exactly':True,'retained_source_names':list(KEEP),'retained_widths':widths,
        'historical_adapter_state_exact_all_seeds':all(r['parity']['max_abs_tensor_difference']==0 for r in frozen['records'] if r['name']=='historical'),
        'independent_numpy_float64_scoring':True,'summary_sha256':base.sha(out/'summary.json'),
        'code':code(),'native_viper_stage_execution':False,'accepted_model_modified':False}
    base.save_json(out/'verified_receipt.json',receipt)
    text=['# GRN-source block removal: completed matched comparison','',
          f"Actions run {summary['run_id']}; commit {summary['commit']}.",'',
          '| Arm | Mean TUNE PD | Canonical HOLD PD | Three-seed mean HOLD PD |','|---|---:|---:|---:|']
    for r in summary['aggregate']:
        text.append(f"| {r['name']} | {r['mean_tune']:.9f} | {r['canonical_hold']:.9f} | {r['mean_hold']:.9f} |")
    text.extend(['',json.dumps(summary['contrast'],sort_keys=True),'',
        'The no_grn arm physically removes the entire GRN-source block before FIT-only grouped-ridge regression, then retrains the asymmetric Hopfield adapter with paired seeds. It does not substitute a restart descriptor or mask an already trained identity. Remaining penalties, input scaling, response target64, donor bank, predicted control/gene shift and original KL training recipe are unchanged.',
        'This is removal from the perturbation identity, not proof of removal from every frozen upstream dependency. The baseline adapter weights and policies replay exactly for all three seeds. A separate full-prior ridge reconstruction checks numerical parity with cached identities; an algebraic zero-block control checks deletion without training another model.',
        'All six HOLD predictions are saved before opening HOLD truth and replay exactly in a fresh verification process. The no-GRN ridge identity and normalizers are independently rebuilt exactly; NumPy float64 correlations verify scoring. Per-seed results and all selections are in summary.json. No model is promoted.'])
    (out/'report.md').write_text('\n'.join(text)+'\n')
    base.log('DROP_GRN_VERIFIED',receipt)


def publish(out):
    from viper._cloud import ViperCloudDestination,manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    check(out,True);check_predictions(out)
    if read(out/'verified_receipt.json')['summary_sha256']!=base.sha(out/'summary.json'):
        raise ValueError('verified summary changed')
    provider=GcsProvider(out,BUCKET)
    prefix='experiments/grn_recovery/drop_grn/'+str(read(out/'summary.json')['run_id'])+'/'
    files=[];sources={}
    for rel,digest in previous.hashes(out).items():
        path=out/rel;identity=SnapshotFileRef(path=prefix+rel,sha256=digest,bytes=path.stat().st_size)
        files.append(identity);sources[identity.path]=path
    raw=(json.dumps({'schema':'rico.grn-block-removal.publication.v1','files':[f.model_dump(mode='json') for f in files],
        'native_viper_stage_execution':False,'accepted_artifacts_modified':False},sort_keys=True,separators=(',',':'))+'\n').encode()
    identity=SnapshotFileRef(path=prefix+'publication_manifest.json',sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
    files.append(identity);sources[identity.path]=raw
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),
        revision=manifest_revision(tuple(files)),sources=sources,files=tuple(files))
    for item in files:
        provider.verify_file(provider.file_ref(snapshot,item.path),item)
    if provider.fetch(provider.file_ref(snapshot,identity.path))!=raw:
        raise ValueError('cloud manifest mismatch')
    result={'snapshot':snapshot.model_dump(mode='json'),'manifest':identity.model_dump(mode='json'),
        'file_count':len(files),'all_cloud_files_verified':True,'native_viper_stage_execution':False,'accepted_model_modified':False}
    base.save_json(out/'cloud_snapshot.ref.json',result);base.log('DROP_GRN_PUBLISHED',result)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('prepare','train','predict','score','verify','publish'))
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();globals()[args.phase](args.output)


if __name__=='__main__':
    main()
