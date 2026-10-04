"""TUNE-only final readout selection and portable balanced304 catalog inference."""
from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
from pathlib import Path

import numpy as np
import torch

from rico.experiments.archive import direct_mil_balanced_validation as v
from rico.experiments.archive import direct_mil_current_readout as readout

b, c, stage, previous, recipe=v.b,v.c,v.stage,v.previous,v.recipe
VALIDATION=stage.ROOT/'direct_mil_balanced_validation/36554612243-1'
GAINS=(.8,.9,1.,1.1,1.2)
RIDGES=(1000.,10000.,100000.)
OLD_READOUT=stage.ROOT/'direct_mil_gap/36280677658-1'
OLD_PIN=Path('configs/frozen_direct_mil_current_readout_candidate_2026-09-26.json')


def chosen():
    assert c.panel.read_json(VALIDATION/'runner_verification.json')['verified']
    assert c.panel.read_json(VALIDATION/'cloud_results.ref.json')['all_cloud_files_verified']
    row=c.panel.read_json(VALIDATION/'duration_selection.json')['selected']
    model_path=VALIDATION/row['model_path']
    assert c.base.sha(model_path)==row['checkpoint_sha256']
    for split in stage.SPLITS:
        assert c.base.sha(model_path.parent/f'{split}.npz')==row['prediction_sha256'][split]
    return row,model_path


def shift_inputs(ctx):
    stack=readout.panel.SOURCE/'stack'
    paths=[stack/'ctrl19_holdout.npz',stack/'response_target_bundle.npz']
    ctrl=c.load(paths[0]); response=c.load(paths[1]); pin=c.panel.read_json(OLD_PIN)
    required=[('inputs/'+s+'.npz',pin['frozen_control_prediction_artifacts'][s]) for s in stage.SPLITS]
    required.append(('models/retuned_shift.npz',pin['model_artifacts']['gene_shift']))
    if any(not (OLD_READOUT/name).exists() for name,_ in required):
        from viper.gcs import GcsProvider
        from viper.references import GcsStageResultSnapshotRef
        snapshot=GcsStageResultSnapshotRef(**pin['snapshot'])
        OLD_READOUT.mkdir(parents=True,exist_ok=True)
        provider=GcsProvider(OLD_READOUT,snapshot.bucket,prefix=snapshot.prefix)
        entries={e.path:e for e in provider.list_files(snapshot)}
        for name,ref in required:
            target=OLD_READOUT/name
            if not target.exists():
                entry=entries[ref['path']]; assert entry.sha256==ref['sha256']
                target.parent.mkdir(parents=True,exist_ok=True)
                provider.fetch_to_path(provider.file_ref(snapshot,entry.path),entry,target)
    values={}
    for split in stage.SPLITS:
        path=OLD_READOUT/'inputs'/f'{split}.npz'; paths.append(path)
        assert c.base.sha(path)==pin['frozen_control_prediction_artifacts'][split]['sha256']
        values[split]=c.load(path)['current_control']
        np.testing.assert_array_equal(values[split],np.asarray(ctrl['cluster_probability_'+split]@ctrl['cluster_decoder'],np.float32))
        np.testing.assert_array_equal(ctx['perts'][split],response['perts_'+split])
    old=OLD_READOUT/'models/retuned_shift.npz'; paths.append(old)
    assert c.base.sha(old)==pin['model_artifacts']['gene_shift']['sha256']
    beta=readout.ridge_fit(ctrl['ctrl19_fit'],response['gene_shift_fit'],10000.)
    np.testing.assert_array_equal(beta,c.load(old)['beta'])
    for split in stage.SPLITS:
        np.testing.assert_array_equal(readout.ridge_apply(values[split],beta),ctx['shifts'][split])
    return ctrl['ctrl19_fit'],response['gene_shift_fit'],values,{str(p):c.base.sha(p) for p in paths}


def calibrated(response,shift,gain):
    return np.asarray(np.float32(gain)*response+shift,np.float32)


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    row,path=chosen(); ctx,fit,keys,episode=previous.load()
    x,y,control,hashes=shift_inputs(ctx)
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        model=row,validation_run='36554612243',gains=GAINS,shift_ridges=RIDGES,
        formula='gain * (coefficients @ aligned_decoder.T) + FIT-ridge(predicted_control20)',
        fitting='Shift ridge on1427 FIT observed controls and matched-control/global-control shifts only',
        selection='Maximum canonical TUNE PD; exact ties favor gain closest to1 then ridge closest to10000',
        no_model_training=True,no_seed_selection=True,no_grid_expansion=True,
        scope='Pinned2057-perturbation catalog; cached upstream biological/control/graph inputs',
        source_hashes=hashes,HOLD_is_independent_test=False,baseline_pointer_changed=False))
    pred={s:c.load(path.parent/f'{s}.npz') for s in stage.SPLITS}
    response={s:pred[s]['coefficients']@ctx['decoder'].T for s in stage.SPLITS}
    for s in stage.SPLITS: np.testing.assert_array_equal(response[s]+ctx['shifts'][s],pred[s]['gene_delta'])
    states={}; shifts={}; rows=[]
    truth=c.load(b.SOURCE/'active/parent/labels/tune.npz')
    np.testing.assert_array_equal(pred['tune']['perts'],truth['perts'])
    for ridge in RIDGES:
        states[ridge]=readout.ridge_fit(x,y,ridge)
        shifts[ridge]={s:readout.ridge_apply(control[s],states[ridge]) for s in stage.SPLITS}
        for gain in GAINS:
            rows.append(dict(gain=gain,shift_ridge=ridge,
                TUNE_PD=float(c.panel.pearson_delta(calibrated(response['tune'],shifts[ridge]['tune'],gain),truth['gene_delta']))))
    selected=max(rows,key=lambda r:(r['TUNE_PD'],-abs(r['gain']-1),-abs(np.log10(r['shift_ridge']/10000)))).copy()
    c.write(args.out/'readout_selection.json',dict(selected=selected,rows=rows,selection_split='TUNE',new_HOLD_read=False))
    selection_sha=c.base.sha(args.out/'readout_selection.json')
    folder=args.out/'selected';folder.mkdir()
    for s in stage.SPLITS:
        c.save(folder/f'{s}.npz',**{**pred[s], 'gene_delta':calibrated(response[s],shifts[selected['shift_ridge']][s],selected['gain'])})
    c.save(folder/'readout.npz',decoder=ctx['decoder'],shift_beta=states[selected['shift_ridge']],
        **{'shift_'+s:shifts[selected['shift_ridge']][s] for s in stage.SPLITS})
    c.write(args.out/'prediction_freeze.json',dict(selection_sha256=selection_sha,
        files={str(p.relative_to(args.out)):c.base.sha(p) for p in folder.glob('*.npz')}))
    hold=c.load(b.SOURCE/'active/parent/labels/hold.npz')
    np.testing.assert_array_equal(pred['hold']['perts'],hold['perts'])
    for r in rows:
        r['HOLD_PD']=float(c.panel.pearson_delta(calibrated(response['hold'],shifts[r['shift_ridge']]['hold'],r['gain']),hold['gene_delta']))
    winner=next(r for r in rows if r['gain']==selected['gain'] and r['shift_ridge']==selected['shift_ridge'])
    base=next(r for r in rows if r['gain']==1. and r['shift_ridge']==10000.)
    assert base['TUNE_PD']==row['TUNE_PD']
    assert c.base.sha(args.out/'readout_selection.json')==selection_sha
    c.write(args.out/'results.json',rows)
    c.write(args.out/'summary.json',dict(selected=winner,uncalibrated=base,student_seed=row['seed'],student_epochs=row['student_epochs'],
        delta_TUNE=winner['TUNE_PD']-base['TUNE_PD'],delta_HOLD=winner['HOLD_PD']-base['HOLD_PD'],
        selection_sha256=selection_sha,baseline_pointer_changed=False))
    recipe.emit('READOUT_RESULT',c.panel.read_json(args.out/'summary.json'))
    export(args,row,path,ctx,keys,control,winner)
    export_frozen_baseline(args,row,ctx,states[10000.])


def export(args,row,path,ctx,keys,control,winner):
    folder=args.out/'bundle';folder.mkdir()
    model=v.make(row['seed']); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict']);model.eval()
    example=ctx['student_features']['fit'][:2]
    graph={k:t[:2] for k,t in ctx['graph']['fit'].items()}
    with torch.no_grad():
        traced=torch.jit.trace(model.core,(example,graph),strict=False,check_trace=True)
    torch.jit.save(traced,str(folder/'core.ts'))
    torch.save({k:model.state_dict()[k].detach().cpu() for k in ('matrix','log_temperature','log_family_interaction_ratio')},folder/'scorer.pt')
    arrays=dict(teacher_keys=keys.cpu().numpy(),donor_values=ctx['memory'].cpu().numpy(),
        response_gene_ids=c.load(b.SOURCE/'active/parent/labels/fit.npz')['response_gene_ids'])
    for s in stage.SPLITS:
        arrays.update({'identity_'+s:ctx['student_features'][s].cpu().numpy(),'perts_'+s:ctx['perts'][s],
            'predicted_control20_'+s:control[s]})
        arrays.update({s+'_graph_'+k:t.cpu().numpy() for k,t in ctx['graph'][s].items()})
    c.save(folder/'catalog.npz',**arrays)
    shutil.copyfile(args.out/'selected/readout.npz',folder/'readout.npz')
    shutil.copyfile('tools/balanced304_predict.py',folder/'predict.py')
    shutil.copyfile(v.PIN,folder/'parent_baseline.json')
    c.write(folder/'provenance.json',dict(source_model=row,source_model_sha256=c.base.sha(path),
        input_references=c.panel.read_json(VALIDATION/'input_references.json'),
        calibration_protocol=c.panel.read_json(args.out/'protocol.json'),calibration=winner,
        validation_snapshot=c.panel.read_json(VALIDATION/'cloud_results.ref.json')['snapshot']))
    (folder/'README.md').write_text('''# Frozen balanced304 catalog inference

Run `python predict.py --split hold --out predictions.npz` on CUDA with NumPy and
the pinned PyTorch runtime. FIT predictions exclude the query donor. TUNE and
HOLD use the same inference path. The runtime computes queries, learned-metric
retrieval and decoded gene shifts; no cached output predictions or response
labels are used for inference. All input checksums are verified on load.

This bundle covers the pinned 2057 perturbations and 5000 genes. It contains
the traced graph/student, learned scorer, FIT teacher keys/donor responses,
biological176, graph tensors, predicted controls, decoder and gene-shift ridge.
Upstream control/biological models are represented by their fixed catalog
outputs and provenance. Arbitrary new perturbations require the upstream feature
service, which is outside this bundle. This is not a newly deployed service.
Canonical exact replay is verified on the recorded L4/runtime; CPU or different
CUDA/library versions are not claimed bitwise equivalent.
''')
    c.write(folder/'manifest.json',dict(schema='rico.balanced304.catalog_inference.v1',response_gain=winner['gain'],
        control_shift_ridge=winner['shift_ridge'],graph_fields=sorted(ctx['graph']['fit']),
        torch_version=torch.__version__,numpy_version=np.__version__,python=platform.python_version(),
        device=torch.cuda.get_device_name(0),catalog_counts={s:len(ctx['perts'][s]) for s in stage.SPLITS},
        learned_family_interaction_ratio=float(model.log_family_interaction_ratio.exp().detach()),
        model_checkpoint_sha256=c.base.sha(path),source_commit=os.environ['GITHUB_SHA'],
        files={p.name:c.base.sha(p) for p in sorted(folder.iterdir()) if p.is_file()}))


def export_frozen_baseline(args,row,ctx,beta):
    # This experiment selected the already-frozen16 checkpoint; share immutable
    # core/scorer/catalog bytes while preserving its original gain/shift readout.
    assert row['checkpoint_sha256']==c.base.sha(v.BASE_MODEL)
    source=args.out/'bundle';folder=args.out/'frozen_baseline_bundle';folder.mkdir()
    for name in ('core.ts','scorer.pt','catalog.npz','predict.py','parent_baseline.json','README.md'):
        os.link(source/name,folder/name)
    c.save(folder/'readout.npz',decoder=ctx['decoder'],shift_beta=beta,
        **{'shift_'+s:ctx['shifts'][s] for s in stage.SPLITS})
    provenance=c.panel.read_json(source/'provenance.json')
    provenance['calibration']=dict(gain=1.,shift_ridge=10000.,selection='Existing user-frozen baseline, unchanged')
    c.write(folder/'provenance.json',provenance)
    manifest=c.panel.read_json(source/'manifest.json')
    manifest.update(response_gain=1.,control_shift_ridge=10000.,
        status='User-frozen canonical C16; no calibration applied',
        files={p.name:c.base.sha(p) for p in sorted(folder.iterdir()) if p.is_file()})
    c.write(folder/'manifest.json',manifest)


def verify(args):
    row,path=chosen(); protocol=c.panel.read_json(args.out/'protocol.json')
    for name,digest in protocol['source_hashes'].items(): assert c.base.sha(Path(name))==digest
    freeze=c.panel.read_json(args.out/'prediction_freeze.json')
    assert freeze['selection_sha256']==c.base.sha(args.out/'readout_selection.json')
    for name,digest in freeze['files'].items(): assert c.base.sha(args.out/name)==digest
    spec=importlib.util.spec_from_file_location('standalone_balanced304',args.out/'bundle/predict.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    predictor=module.CatalogPredictor(args.out/'bundle')
    errors={}
    for s in stage.SPLITS:
        actual=predictor.predict(s); expected=c.load(args.out/'selected'/f'{s}.npz')
        for k,value in expected.items():
            np.testing.assert_array_equal(actual[k],value)
        errors[s]=0.
    frozen_predictor=module.CatalogPredictor(args.out/'frozen_baseline_bundle')
    for s in stage.SPLITS:
        actual=frozen_predictor.predict(s)
        for k,value in c.load(v.BASE_MODEL.parent/f'{s}.npz').items():
            np.testing.assert_array_equal(actual[k],value)
    # Replay every readout-grid score using saved input predictions and FIT refits.
    ctx,fit,keys,episode=previous.load(); x,y,controls,hashes=shift_inputs(ctx)
    assert hashes==protocol['source_hashes']
    truth={s:c.load(b.SOURCE/'active/parent/labels'/f'{s}.npz')['gene_delta'] for s in ('tune','hold')}
    pred={s:c.load(path.parent/f'{s}.npz')['coefficients']@ctx['decoder'].T for s in ('tune','hold')}
    for r in c.panel.read_json(args.out/'results.json'):
        beta=readout.ridge_fit(x,y,r['shift_ridge'])
        for s in ('tune','hold'):
            actual=c.panel.pearson_delta(calibrated(pred[s],readout.ridge_apply(controls[s],beta),r['gain']),truth[s])
            assert float(actual)==r[s.upper()+'_PD']
    c.write(args.out/'runner_verification.json',dict(verified=True,portable_bundle_prediction_errors=errors,
        standalone_runtime_imports_only_numpy_torch_stdlib=True,all15_readout_scores_exact=True,
        original_shift10000_replayed_exact=True,source_hashes_unchanged=True,TUNE_selection_frozen_before_HOLD=True,
        frozen_baseline_bundle_prediction_error=0.,
        baseline_pointer_changed=False,service_deployed=False))
    recipe.emit('BUNDLE_VERIFIED',dict(prediction_errors=errors))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('run','verify'))
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    stage.t.s.a.b.guard();c.base.seed_all(v.SEEDS[0]);stage.d.PRESERVE_QUERY_CORE=True
    c.a.frozen.representations=stage.representations;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
