"""Carry the TUNE-selected rebuilt teacher into the final descriptor/readout test."""
from __future__ import annotations
import argparse, os, shutil
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from rico.experiments.archive import direct_mil_modern_family_calibration as cal
c=cal.c;s=cal.d.s
PREVIOUS=c.gap.ROOT/'36307165170-1'
VARIANTS={'current_teacher10':{},'descriptor_student_teacher10':{'descriptor':'full'}}


def prepare(args):
    c.a.readout.guard();args.out.mkdir(parents=True,exist_ok=False)
    assert c.panel.read_json(PREVIOUS/'runner_verification.json')['max_absolute_error']==0.
    cloud=c.panel.read_json(PREVIOUS/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
    for n in ('family.npz','response_targets.npz','response64_bags.npz'):os.link(PREVIOUS/n,args.out/n)
    os.link(cal.PARENT/'descriptor.npz',args.out/'descriptor.npz')
    for n in ('labels','controls'):shutil.copytree(PREVIOUS/n,args.out/n,copy_function=os.link)
    shutil.copytree(c.ARCHIVE/'teachers/10',args.out/'teacher10',copy_function=os.link)
    archive=c.panel.read_json(c.ARCHIVE/'tune_records.json')
    means={v:float(np.mean([r['tune_PD'] for r in archive if r['variant']==v])) for v in {r['variant'] for r in archive}}
    assert max(means,key=means.get)=='teacher10'
    c.write(args.out/'protocol.json',{'variants':VARIANTS,'teacher_epoch':10,'student_epoch':16,'seeds':s.SEEDS,
       'teacher_selection_mean_TUNE':means,'teacher_selected_by':'prior duration mean TUNE, not HOLD',
       'calibration_modes':cal.MODES,'fixed':'same response basis, targets, donor values, student objective/scorer; cluster predictor/control descriptors/gene shift unchanged',
       'selection':'mean TUNE among all 12 teacher x descriptor x readout configurations; includes previous original-teacher panel',
       'reference_run':'36307165170','reference_viper':cloud['snapshot'],
       'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
       'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def teacher_data(args,data):
    p=args.out/'teacher10/keys.npz'
    return {**data,'keys':F.normalize(torch.as_tensor(c.load(p)['keys'],device='cuda'),dim=1),
        'hashes':{**data['hashes'],'rebuilt_teacher10_keys':c.base.sha(p),'rebuilt_teacher10_checkpoint':c.base.sha(args.out/'teacher10/teacher.pt')}}


def students(args):
    s.SPECS.update(VARIANTS);_,truth,_,data=c.t.context(args);data=teacher_data(args,data);rows=[]
    for variant in VARIANTS:
        vdata=s.data_for(args,data,variant)
        for seed in s.SEEDS:
            reference=c.ARCHIVE/'arms'/f'teacher10_s{seed}';reused=variant=='current_teacher10'
            if reused:
                model=s.initialize(vdata,variant,seed);model.load_state_dict(torch.load(reference/'model.pt',map_location='cuda',weights_only=False)['state_dict']);history=c.panel.read_json(reference/'tune_result.json')['history']
            else:model,history=s.train(vdata,variant,seed)
            row=s.record(args,model,vdata,variant,seed,truth,history,reused=reused)
            folder=args.out/'arms'/row['arm']
            if reused:
                for split in c.a.SPLITS:
                    a,b=c.load(folder/(split+'.npz')),c.load(reference/(split+'.npz'))
                    for key in b:np.testing.assert_array_equal(a[key],b[key])
            row.update(teacher_epoch=10,teacher_population='restored',teacher_checkpoint_sha256=c.base.sha(args.out/'teacher10/teacher.pt'))
            c.write(folder/'tune_result.json',row);dest=args.out/'upstream'/row['arm'];dest.parent.mkdir(exist_ok=True);shutil.move(str(folder),str(dest));rows.append(row)
    c.write(args.out/'upstream_records.json',rows)


def verify_students(args):
    s.SPECS.update(VARIANTS);_,_,_,data=c.t.context(args);data=teacher_data(args,data);errors={}
    for r in c.panel.read_json(args.out/'upstream_records.json'):
        vdata=s.data_for(args,data,r['variant']);model=s.initialize(vdata,r['variant'],r['seed']);folder=args.out/'upstream'/r['arm']
        assert c.base.sha(folder/'model.pt')==r['checkpoint_sha256'];model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval();pred,_=c.pop.predict(model,vdata)
        for split in c.a.SPLITS:
            for k,v in c.load(folder/(split+'.npz')).items():
                np.testing.assert_array_equal(v,pred[split][k])
                if v.dtype.kind in 'fc':errors[r['arm']+'/'+split+'/'+k]=float(abs(v-pred[split][k]).max())
    c.write(args.out/'upstream_verification.json',{'verified':True,'max_absolute_error':max(errors.values()),'errors':errors})


def calibrate(args):
    cal.calibrate(args)
    frozen=c.panel.read_json(args.out/'tune_freeze.json');previous=c.panel.read_json(PREVIOUS/'tune_freeze.json')
    frozen['new_teacher_mean_TUNE']=dict(frozen['mean_TUNE']);frozen['mean_TUNE'].update(previous['mean_TUNE']);frozen['selected']=max(frozen['mean_TUNE'],key=frozen['mean_TUNE'].get)
    frozen['selection_scope']='both teacher conditions; two student descriptors; three readout modes; three paired student seeds'
    c.write(args.out/'tune_freeze.json',frozen)


def evaluate(args):
    freeze=c.panel.read_json(args.out/'tune_freeze.json');rows=c.panel.read_json(args.out/'tune_records.json');truth=c.load(args.out/'labels/hold.npz')
    for r in rows:
        path=args.out/'arms'/r['arm']/'hold.npz';assert c.base.sha(path)==freeze['prediction_hashes'][r['arm']];z=c.load(path)
        np.testing.assert_array_equal(z['perts'],truth['perts']);up=c.load(args.out/'upstream'/r['upstream_arm']/'hold.npz')
        r.update(step02_hold_PD=float(c.panel.pearson_delta(up['gene_delta'],truth['gene_delta'])),step03_hold_PD=float(c.panel.pearson_delta(z['gene_delta'],truth['gene_delta'])),
            original_current_truth_hold_PD=float(c.panel.pearson_delta(z['gene_delta'],truth['current_gene_delta'])),query_only_hold_PD=float(c.panel.pearson_delta(z['gene_delta_q_only'],truth['gene_delta'])),
            selected_by_TUNE=f"{r['variant']}:{r['mode']}"==freeze['selected'])
        print('FINAL_HOLD',r['arm'],r['tune_PD'],r['step02_hold_PD'],r['step03_hold_PD'],flush=True)
    c.write(args.out/'results.json',rows)
    combined=rows+c.panel.read_json(PREVIOUS/'results.json');summary={}
    for r in combined:r['selected_by_TUNE']=f"{r['variant']}:{r['mode']}"==freeze['selected']
    for key in freeze['mean_TUNE']:
        rr=[r for r in combined if f"{r['variant']}:{r['mode']}"==key];assert len(rr)==3
        summary[key]={'mean_TUNE':float(np.mean([r['tune_PD'] for r in rr])),'mean_Step02_HOLD':float(np.mean([r['step02_hold_PD'] for r in rr])),'mean_Step03_HOLD':float(np.mean([r['step03_hold_PD'] for r in rr]))}
    c.write(args.out/'combined_results.json',combined);c.write(args.out/'summary.json',{'selected':freeze['selected'],'variants':summary})
    lines=['| Arm | TUNE PD | Step02 HOLD | Step03 HOLD | Original truth HOLD |','|---|---:|---:|---:|---:|']
    for r in combined:lines.append(f"| {r['arm']} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['original_current_truth_hold_PD']:.9f} |")
    (args.out/'results.md').write_text('\n'.join(lines)+'\n')


def verify(args):
    cal.verify(args)
    result=c.panel.read_json(args.out/'runner_verification.json')
    result['upstream_student_replay']=c.panel.read_json(args.out/'upstream_verification.json')['max_absolute_error']
    c.write(args.out/'runner_verification.json',result)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','students','verify_students','calibrate','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();c.a.readout.guard();globals()[args.phase](args)
if __name__=='__main__':main()
