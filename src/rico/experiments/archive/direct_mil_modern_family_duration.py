"""Bounded rank64 check and matched training curves selected by TUNE only."""
from __future__ import annotations
import argparse,os,shutil
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_modern_family_screen as s
from rico.experiments.archive import direct_mil_modern_family_replay as replay
c=s.c
PARENT=c.gap.ROOT/'36306020429-1'
NEW={'family64_student':{'descriptor':'family64'},'family64_similarity':{'similarity':'family64','frozen_student':True},'family64_both':{'descriptor':'family64','similarity':'family64'}}
BASE_DATA=s.data_for
EPOCHS=(8,16,32,48,64,80,96)


def data_for(args,data,variant):
    if variant not in NEW:return BASE_DATA(args,data,variant)
    out={**data};z=c.load(args.out/'descriptor.npz');family={sp:torch.as_tensor(z['family_'+sp][:,:64],device='cuda') for sp in c.a.SPLITS}
    if NEW[variant].get('descriptor'):out['student_features']={sp:torch.cat([family[sp],data['legacy'][sp][:,64:]],1) for sp in c.a.SPLITS}
    if NEW[variant].get('similarity'):out['similarity']=family
    out['hashes']={**data['hashes'],'modern_descriptor':c.base.sha(args.out/'descriptor.npz'),'restored_response_targets':c.base.sha(args.out/'response_targets.npz')}
    return out


def activate():s.SPECS.update(NEW);s.data_for=data_for


def prepare(args):
    c.a.readout.guard();args.out.mkdir(parents=True,exist_ok=False)
    assert c.panel.read_json(PARENT/'runner_verification.json')['max_absolute_error']==0.
    for n in ('family.npz','response_targets.npz','response64_bags.npz','descriptor.npz','family_build.json'):os.link(PARENT/n,args.out/n)
    shutil.copytree(PARENT/'labels',args.out/'labels',copy_function=os.link)
    shutil.copytree(PARENT/'arms',args.out/'arms',copy_function=os.link)
    c.write(args.out/'protocol.json',{'new_rank_arms':NEW,'rank':'leading64 columns of the same FIT-PCA144; keep existing PPI112; no new fitted response information',
       'duration_selection':'best modern retrained variant by mean TUNE among the prior screen plus new rank64 arms; compare against current at identical checkpoints',
       'epochs':EPOCHS,'seeds':s.SEEDS,'selection':'mean TUNE, never best HOLD or individual seed','FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
       'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'parent_viper':c.panel.read_json(PARENT/'cloud_results.ref.json')['snapshot']})
    c.write(args.out/'descriptor_full_chain_replay.json',replay.replay(s.BUILDER))


def students(args):
    activate();_,truth,_,data=c.t.context(args);rows=c.panel.read_json(PARENT/'tune_records.json')
    for variant,spec in NEW.items():
        d=data_for(args,data,variant)
        for seed in s.SEEDS:
            if spec.get('frozen_student'):
                model=s.initialize(d,variant,seed);ref=c.ARCHIVE/'arms'/f'old_teacher_s{seed}';model.load_state_dict(torch.load(ref/'model.pt',map_location='cuda',weights_only=False)['state_dict']);history=c.panel.read_json(ref/'tune_result.json')['history']
            else:model,history=s.train(d,variant,seed)
            rows.append(s.record(args,model,d,variant,seed,truth,history,reused=spec.get('frozen_student',False)))
    means={v:float(np.mean([r['tune_PD'] for r in rows if r['variant']==v])) for v in s.SPECS};eligible=[v for v in s.SPECS if v!='current' and not s.SPECS[v].get('frozen_student')];best=max(eligible,key=means.get)
    c.write(args.out/'rank_freeze.json',{'mean_TUNE':means,'modern_variant_for_duration':best,'HOLD_not_opened_for_new_arms':True})
    # Original epoch16 results become screen-only entries, retaining exact provenance.
    for r in rows:r['phase']='rank_screen'
    for variant in ('current',best):
        d=data_for(args,data,variant)
        for seed in s.SEEDS:
            def callback(model,epoch,history):
                if epoch not in EPOCHS:return
                name=f'{variant}_s{seed}_e{epoch}';row=s.record(args,model,d,variant,seed,truth,history,epoch=epoch,name=name);row['phase']='duration';rows.append(row)
            s.train(d,variant,seed,epochs=96,callback=callback)
    curve={f'{v}@{epoch}':float(np.mean([r['tune_PD'] for r in rows if r['variant']==v and r['student_epoch']==epoch and r['phase']=='duration'])) for v in ('current',best) for epoch in EPOCHS}
    selected=max(curve,key=curve.get);v,epoch=selected.split('@')
    c.write(args.out/'tune_records.json',rows);c.write(args.out/'tune_freeze.json',{'rank_mean_TUNE':means,'duration_mean_TUNE':curve,'modern_variant':best,'selected':selected,'selected_variant':v,'selected_epoch':int(epoch),'all_predictions_frozen':True,'HOLD_truth_opened_for_new_arms':False,'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})
    print('MODERN_FAMILY_DURATION_FREEZE',curve,selected,flush=True)


def evaluate(args):
    activate();freeze=c.panel.read_json(args.out/'tune_freeze.json');rows=c.panel.read_json(args.out/'tune_records.json');truth=c.load(args.out/'labels/hold.npz')
    for r in rows:
        p=args.out/'arms'/r['arm']/'hold.npz';assert c.base.sha(p)==freeze['prediction_hashes'][r['arm']];z=c.load(p);np.testing.assert_array_equal(z['perts'],truth['perts']);pd=float(c.panel.pearson_delta(z['gene_delta'],truth['gene_delta']));old=float(c.panel.pearson_delta(z['gene_delta'],truth['current_gene_delta']))
        r.update(step02_hold_PD=pd,step03_hold_PD=pd,original_current_truth_hold_PD=old,query_only_hold_PD=float(c.panel.pearson_delta(z['gene_delta_q_only'],truth['gene_delta'])),selected_by_TUNE=r['variant']==freeze['selected_variant'] and r['student_epoch']==freeze['selected_epoch'] and r['phase']=='duration')
        print('MODERN_DURATION_HOLD',r['arm'],r['tune_PD'],pd,flush=True)
    c.write(args.out/'results.json',rows);curve={}
    for v in ('current',freeze['modern_variant']):
        for epoch in EPOCHS:
            rr=[r for r in rows if r['variant']==v and r['student_epoch']==epoch and r['phase']=='duration'];curve[f'{v}@{epoch}']={'mean_TUNE':float(np.mean([r['tune_PD'] for r in rr])),'mean_HOLD':float(np.mean([r['step03_hold_PD'] for r in rr]))}
    ranks={v:{'mean_TUNE':float(np.mean([r['tune_PD'] for r in rows if r['variant']==v and r['phase']=='rank_screen'])),'mean_HOLD':float(np.mean([r['step03_hold_PD'] for r in rows if r['variant']==v and r['phase']=='rank_screen']))} for v in s.SPECS}
    c.write(args.out/'summary.json',{'selected':freeze['selected'],'rank_variants':ranks,'duration_variants':curve})
    lines=['| Arm | Phase | TUNE PD | Step02 HOLD | Step03 HOLD | Original truth HOLD |','|---|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['arm']} | {r['phase']} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['original_current_truth_hold_PD']:.9f} |")
    (args.out/'results.md').write_text('\n'.join(lines)+'\n')


def verify(args):activate();s.verify(args)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();c.a.readout.guard();globals()[args.phase](args)
if __name__=='__main__':main()
