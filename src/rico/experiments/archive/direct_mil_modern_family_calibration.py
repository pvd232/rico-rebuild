"""Fixed FIT-only Step03 comparison on TUNE-selected upstream checkpoints."""
from __future__ import annotations
import argparse, os, shutil, hashlib
from pathlib import Path
import numpy as np
from rico.experiments.archive import direct_mil_modern_family_duration as d
c=d.c
readout=c.a.readout
PARENT=c.gap.ROOT/'36306454400-1'
MODES=('none','calibration_no_routes','calibration_routes16')


def prepare(args):
    readout.guard();args.out.mkdir(parents=True,exist_ok=False)
    assert c.panel.read_json(PARENT/'runner_verification.json')['max_absolute_error']==0.
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
    freeze=c.panel.read_json(PARENT/'tune_freeze.json')
    selected={v:max(d.EPOCHS,key=lambda e:freeze['duration_mean_TUNE'][f'{v}@{e}']) for v in ('current',freeze['modern_variant'])}
    # Read TUNE records only; parent HOLD results never enter selection.
    rows=[r for r in c.panel.read_json(PARENT/'tune_records.json') if r['phase']=='duration' and r['student_epoch']==selected[r['variant']]]
    for n in ('family.npz','response_targets.npz','response64_bags.npz'):os.link(PARENT/n,args.out/n)
    shutil.copytree(PARENT/'labels',args.out/'labels',copy_function=os.link)
    cfg=c.panel.read_json(c.pop.CONFIG)
    for split in c.a.SPLITS:
        src=c.pop.ROOT/'inputs'/(split+'.npz');assert c.base.sha(src)==cfg['frozen_control_prediction_artifacts'][split]['sha256']
        dest=args.out/'controls'/(split+'.npz');dest.parent.mkdir(exist_ok=True);os.link(src,dest)
    for r in rows:
        src=PARENT/'arms'/r['arm'];assert c.base.sha(src/'model.pt')==r['checkpoint_sha256'];assert c.base.sha(src/'hold.npz')==r['hold_prediction_sha256']
        shutil.copytree(src,args.out/'upstream'/r['arm'],copy_function=os.link)
    c.write(args.out/'upstream_records.json',rows)
    c.write(args.out/'protocol.json',{'modes':MODES,'selected_upstream_epochs_by_mean_TUNE':selected,'parent_run':'36306454400','parent_viper':cloud['snapshot'],
        'calibration_settings':{'ridge_alpha':1400.,'shrink':.58,'slope_ridge':10.,'slope_clip':[.75,1.35]},
        'routes':'FIT-only signed rebuilt-response-program coactivation spectral16; frozen decoder; no archived routes',
        'fixed':'upstream student/teacher/response targets/decoder; existing cluster control prediction and gene-shift alpha10000; no control fitting',
        'selection':'mean TUNE across three paired seeds; upstream epochs selected independently before calibration; no HOLD selection',
        'FIT_prediction_scope':'leave-self-donor-out; supervised FIT student identities, not out-of-fold',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def prediction_inputs(args,row):
    decoder=c.load(args.out/'models/decoder.npz')['decoder'];shifts=c.load(args.out/'models/shifts.npz');routes=c.load(args.out/'models/routes16.npz')
    controls={s:c.load(args.out/'controls'/(s+'.npz'))['current_control'] for s in c.a.SPLITS}
    source={s:c.load(args.out/'upstream'/row['upstream_arm']/(s+'.npz')) for s in c.a.SPLITS}
    route_on=row['mode']=='calibration_routes16';features={};primary={}
    for s in c.a.SPLITS:
        features[s]={};primary[s]={}
        for suffix in ('','_q_only'):
            coeff=source[s]['coefficients'+suffix]
            value=np.asarray(coeff@decoder.T+shifts[s],np.float32)
            if s!='fit':np.testing.assert_array_equal(value,source[s]['gene_delta'+suffix])
            primary[s][suffix]=value
            features[s][suffix]=readout.features(coeff,controls[s],readout.route_apply(coeff,routes) if route_on else None)
    return source,features,primary


def calibrate(args):
    readout.guard();_,truth,arrays,data=c.t.context(args)
    c.save(args.out/'models/decoder.npz',decoder=data['decoder']);c.save(args.out/'models/shifts.npz',**data['shifts'])
    routes,stats=readout.route_fit(arrays['rebuilt_fit'],arrays['decoder_rebuilt']);c.save(args.out/'models/routes16.npz',**routes);c.write(args.out/'route_diagnostics.json',stats)
    rows=[]
    for upstream in c.panel.read_json(args.out/'upstream_records.json'):
        for mode in MODES:
            name=upstream['arm']+'_'+mode;folder=args.out/'arms'/name;folder.mkdir(parents=True)
            row={**upstream,'arm':name,'upstream_arm':upstream['arm'],'mode':mode,'phase':'calibration','student_retrained':False,
                'upstream_source_commit':upstream['source_commit'],'upstream_github_run_id':upstream['github_run_id'],
                'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
                'changed_components':{'readout':mode,'upstream_descriptor':upstream['variant']}}
            source,feature,primary=prediction_inputs(args,row)
            state=None if mode=='none' else readout.fit_calibration(feature['fit'][''],primary['fit'][''],truth['fit'])
            if state is not None:c.save(folder/'calibration.npz',**state)
            result={}
            for s in c.a.SPLITS:
                result[s]={suffix:primary[s][suffix] if state is None else readout.apply_calibration(feature[s][suffix],primary[s][suffix],state) for suffix in ('','_q_only')}
                if s=='fit':
                    c.write(folder/'fit_prediction_hashes.json',{suffix:hashlib.sha256(np.ascontiguousarray(result[s][suffix]).tobytes()).hexdigest() for suffix in ('','_q_only')})
                else:c.save(folder/(s+'.npz'),perts=source[s]['perts'],gene_delta=result[s][''],gene_delta_q_only=result[s]['_q_only'])
            row.update(tune_PD=float(c.panel.pearson_delta(result['tune'][''],truth['tune'])),fit_PD=float(c.panel.pearson_delta(result['fit'][''],truth['fit'])),
                upstream_tune_PD=upstream['tune_PD'],hold_prediction_sha256=c.base.sha(folder/'hold.npz'),
                calibration_sha256=None if state is None else c.base.sha(folder/'calibration.npz'),
                calibration_feature_width=None if state is None else feature['fit'][''].shape[1]+1,
                route_state_sha256=c.base.sha(args.out/'models/routes16.npz'),
                control_input_hashes={s:c.base.sha(args.out/'controls'/(s+'.npz')) for s in c.a.SPLITS})
            if mode=='none':assert row['tune_PD']==upstream['tune_PD']
            c.write(folder/'tune_result.json',row);rows.append(row);print('CALIBRATION_TUNE',name,row['tune_PD'],flush=True)
    means={f"{r['variant']}:{r['mode']}":float(np.mean([x['tune_PD'] for x in rows if x['variant']==r['variant'] and x['mode']==r['mode']])) for r in rows}
    c.write(args.out/'tune_records.json',rows);c.write(args.out/'tune_freeze.json',{'mean_TUNE':means,'selected':max(means,key=means.get),'selection':'mean TUNE across seeds',
        'HOLD_truth_opened_for_new_arms':False,'all_predictions_frozen':True,'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})


def evaluate(args):
    readout.guard();freeze=c.panel.read_json(args.out/'tune_freeze.json');rows=c.panel.read_json(args.out/'tune_records.json');truth=c.load(args.out/'labels/hold.npz')
    for r in rows:
        path=args.out/'arms'/r['arm']/'hold.npz';assert c.base.sha(path)==freeze['prediction_hashes'][r['arm']];z=c.load(path)
        np.testing.assert_array_equal(z['perts'],truth['perts']);up=c.load(args.out/'upstream'/r['upstream_arm']/'hold.npz')
        r.update(step02_hold_PD=float(c.panel.pearson_delta(up['gene_delta'],truth['gene_delta'])),step03_hold_PD=float(c.panel.pearson_delta(z['gene_delta'],truth['gene_delta'])),
            original_current_truth_hold_PD=float(c.panel.pearson_delta(z['gene_delta'],truth['current_gene_delta'])),query_only_hold_PD=float(c.panel.pearson_delta(z['gene_delta_q_only'],truth['gene_delta'])),
            selected_by_TUNE=f"{r['variant']}:{r['mode']}"==freeze['selected'])
        print('CALIBRATION_HOLD',r['arm'],r['tune_PD'],r['step02_hold_PD'],r['step03_hold_PD'],flush=True)
    summary={}
    for key in freeze['mean_TUNE']:
        rr=[r for r in rows if f"{r['variant']}:{r['mode']}"==key]
        summary[key]={'mean_TUNE':float(np.mean([r['tune_PD'] for r in rr])),'mean_Step02_HOLD':float(np.mean([r['step02_hold_PD'] for r in rr])),'mean_Step03_HOLD':float(np.mean([r['step03_hold_PD'] for r in rr]))}
    c.write(args.out/'results.json',rows);c.write(args.out/'summary.json',{'selected':freeze['selected'],'variants':summary})
    lines=['| Arm | TUNE PD | Step02 HOLD | Step03 HOLD | Original truth HOLD |','|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['arm']} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['original_current_truth_hold_PD']:.9f} |")
    (args.out/'results.md').write_text('\n'.join(lines)+'\n')


def verify(args):
    readout.guard();rows=c.panel.read_json(args.out/'results.json');errors={}
    for r in rows:
        folder=args.out/'arms'/r['arm'];state=None
        if r['calibration_sha256'] is not None:
            assert c.base.sha(folder/'calibration.npz')==r['calibration_sha256'];state=c.load(folder/'calibration.npz')
        _,features,primary=prediction_inputs(args,r)
        for s in c.a.SPLITS:
            z=None if s=='fit' else c.load(folder/(s+'.npz'))
            for suffix in ('','_q_only'):
                pred=primary[s][suffix] if state is None else readout.apply_calibration(features[s][suffix],primary[s][suffix],state)
                if s=='fit':
                    assert hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest()==c.panel.read_json(folder/'fit_prediction_hashes.json')[suffix]
                    errors[r['arm']+'/'+s+suffix]=0.
                else:
                    np.testing.assert_array_equal(pred,z['gene_delta'+suffix]);errors[r['arm']+'/'+s+suffix]=float(abs(pred-z['gene_delta'+suffix]).max())
    c.write(args.out/'runner_verification.json',{'verified':True,'max_absolute_error':max(errors.values()),'errors':errors,'no_fitting_or_response_truth_used':True,
        'upstream_student_replay':'parent36306454400:0.0','source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','calibrate','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();globals()[args.phase](args)
if __name__=='__main__':main()
