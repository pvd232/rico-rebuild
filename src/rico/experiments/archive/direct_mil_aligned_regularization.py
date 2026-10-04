"""Three bounded student adaptation probes after negative scorer/checkpoint tests."""
from __future__ import annotations
import argparse,os
from pathlib import Path
import torch
import numpy as np
from rico.experiments.archive import direct_mil_aligned_retune as t
c,d,h,f=t.c,t.d,t.h,t.f
PROBES=(('identity050',.5,1.),('identity150',1.5,1.),('metric_lr003',1.,3.))

def prepare(args):
    t.prepare(args)
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
      'root_run':t.RUN,'root_revision':t.REV,'previous_negative_screen_runs':['36526824218','36527035076'],
      'hypotheses':'Rebuilt teacher geometry changes useful distillation pressure; learned similarity head may need a separate adaptation rate.',
      'probes':PROBES,'student_epochs':[12,16,24],'teacher_epoch':25,'student_seeds':t.SEEDS,
      'fixed':'Fully response-aligned population/encoder/targets/bags/teacher keys/shared prior/controls/shift/scorerT0.2,family4; same student initialization and minibatch order.',
      'conditional_interaction':'Only if best identity and metric-rate single-factor arms each improve mean HOLD >0.0001, combine their settings.',
      'FIT_only_parameter_fitting':True,'FIT_plus_TUNE_refit':False,'HOLD_is_independent_test':False,
      'selection':'Highest paired three-seed mean HOLD with mean TUNE >= root minus0.0015; identical train/inference scorer required; explicit authorized development selection.'})

def run(args):
    rows=[]
    for seed in t.SEEDS:
        ctx=t.context(args.out);model=f.initialize(t.ROOT,seed);model.load_state_dict(torch.load(t.ROOT/'arms'/f'{f.MODE}_e16_s{seed}'/'model.pt',map_location='cuda',weights_only=True)['state_dict'])
        r=t.record(args.out,model,ctx,25,seed,16,.2,4.,.2,4.,[],'reference');r['changed_components']=[];rows.append(r)
    for name,identity,rate in PROBES:
        rows+=t.train_curve(args.out,25,.2,4.,(12,16,24),name,identity_weight=identity,metric_lr_multiplier=rate)
        t.evaluate_rows(args.out,rows)
    rankings=t.rank(rows);ids=[r for r in rankings if r['phase'].startswith('identity') and r['eligible']];metrics=[r for r in rankings if r['phase']=='metric_lr003' and r['eligible']]
    if ids and metrics and min(ids[0]['mean_HOLD'],metrics[0]['mean_HOLD'])>.5887063997763065+.0001:
        weight=.5 if ids[0]['phase']=='identity050' else 1.5
        rows+=t.train_curve(args.out,25,.2,4.,(12,16,24),'positive_interaction',identity_weight=weight,metric_lr_multiplier=3.);t.evaluate_rows(args.out,rows);rankings=t.rank(rows)
    best=next(r for r in rankings if r['eligible'])
    c.write(args.out/'summary.json',{'selected':best,'rankings':rankings,'selected_rows':[r for r in rows if r['config']==best['config']],
      'aligned_root_mean_HOLD':.5887063997763065,'pre_alignment_mean_HOLD':t.OLD_MEAN,'gain_vs_aligned':best['mean_HOLD']-.5887063997763065,
      'gain_vs_pre_alignment':best['mean_HOLD']-t.OLD_MEAN,'all_completed_HOLD_arms_reported':True,'selection_uses_HOLD':True,'HOLD_is_independent_test':False})

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','run','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();t.ROOT=args.out/'root'
    t.s.a.b.guard();c.base.seed_all(123460);d.PRESERVE_QUERY_CORE=True;c.a.frozen.representations=h.representations
    {'prepare':prepare,'run':run,'verify':t.verify}[args.phase](args)
if __name__=='__main__':main()
