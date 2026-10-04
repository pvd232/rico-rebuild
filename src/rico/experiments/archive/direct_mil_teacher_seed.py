"""Paired teacher RNG sensitivity, with all three student seeds per teacher."""
from __future__ import annotations
import argparse,os,shutil
from pathlib import Path
import numpy as np
from rico.experiments.archive import direct_mil_teacher_closure as c
PARENT=c.gap.ROOT/'36303982311-1'
SPECS={f'{v}_tseed{seed}':(0,0,0) if v=='original' else (1,1,1) for seed in c.SEEDS for v in ('original','rebuilt')}
ORIGINAL_BUNDLE=c.teacher_bundle

def bundle(args,spec):
    b=ORIGINAL_BUNDLE(args,spec)
    if spec==(1,1,1):
        z=c.load(args.out/'response64_bags.npz');b.bags_fit=z['bags'];b.masks_fit=z['masks']
    return b

def prepare(args):
    args.out.mkdir(parents=True,exist_ok=False)
    manifest=c.panel.read_json(PARENT/'input_manifest.json');expected={**manifest['protocol']['inputs'],**manifest['files_sha256']}
    assert c.panel.read_json(PARENT/'cloud_results.ref.json')['all_cloud_files_verified']
    for name in ('family.npz','response_targets.npz','response64_bags.npz','old_response64_bags.npz','teacher_inputs.npz'):
        assert c.base.sha(PARENT/name)==expected[name];os.link(PARENT/name,args.out/name)
    shutil.copytree(PARENT/'labels',args.out/'labels',copy_function=os.link)
    c.write(args.out/'protocol.json',{'teacher_seeds':c.SEEDS,'student_seeds':c.SEEDS,'teacher_epoch':25,'student_epoch':16,
        'comparison':'original modern teacher versus fully rebuilt teacher with restored FIT cells',
        'changed':'teacher inputs/population under paired teacher and minibatch RNG; student inputs fixed to rebuilt Family64, response basis, donors and targets; controls fixed',
        'selection':'mean TUNE across all nine teacher/student seed pairs; no seed cherry-picking',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})

def teachers(args):
    c.teacher_bundle=bundle
    for name,spec in SPECS.items():
        seed=int(name.split('tseed')[-1]);previous=c.base.SEED;c.base.SEED=seed
        try:c.train_one(args,name,spec)
        finally:c.base.SEED=previous
        if seed==123460:
            source=PARENT/'teachers/original_replay/keys.npz' if spec==(0,0,0) else c.ARCHIVE/'teachers/25/keys.npz'
            # The preceding runs already fixed both endpoints at teacher seed123460.
            expected=c.load(source)['keys'];actual=c.load(args.out/'teachers'/name/'keys.npz')['keys'];np.testing.assert_array_equal(expected,actual)

def students(args):
    c.SPECS=SPECS;c.students(args)
    rows=c.panel.read_json(args.out/'tune_records.json')
    for r in rows:r.update(teacher_seed=int(r['variant'].split('tseed')[-1]),teacher_condition=r['variant'].split('_tseed')[0])
    means={v:float(np.mean([r['tune_PD'] for r in rows if r['teacher_condition']==v])) for v in ('original','rebuilt')}
    freeze=c.panel.read_json(args.out/'tune_freeze.json');freeze.update(condition_mean_TUNE=means,selected_condition=max(means,key=means.get),selection_unit='condition mean across nine seed pairs, not best seed')
    c.write(args.out/'tune_records.json',rows);c.write(args.out/'tune_freeze.json',freeze)

def evaluate(args):
    c.SPECS=SPECS;c.evaluate(args)
    rows=c.panel.read_json(args.out/'results.json');freeze=c.panel.read_json(args.out/'tune_freeze.json')
    for r in rows:r['selected_by_TUNE']=r['teacher_condition']==freeze['selected_condition']
    summary={'selected_condition':freeze['selected_condition'],'conditions':{},'paired_teacher_effects':{}}
    for v in ('original','rebuilt'):
        rr=[r for r in rows if r['teacher_condition']==v];summary['conditions'][v]={k:float(np.mean([r[f] for r in rr])) for k,f in [('mean_TUNE','tune_PD'),('mean_HOLD','step03_hold_PD')]}
    for seed in c.SEEDS:
        pair={v:{k:float(np.mean([r[f] for r in rows if r['teacher_seed']==seed and r['teacher_condition']==v])) for k,f in [('TUNE','tune_PD'),('HOLD','step03_hold_PD')]} for v in ('original','rebuilt')}
        summary['paired_teacher_effects'][str(seed)]={**pair,'rebuilt_minus_original':{k:pair['rebuilt'][k]-pair['original'][k] for k in ('TUNE','HOLD')}}
    c.write(args.out/'results.json',rows);c.write(args.out/'seed_summary.json',summary);print('TEACHER_SEED_EFFECT',summary,flush=True)

def verify(args):c.SPECS=SPECS;c.teacher_bundle=bundle;c.verify(args)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','teachers','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();c.a.readout.guard();globals()[args.phase](args)
if __name__=='__main__':main()
