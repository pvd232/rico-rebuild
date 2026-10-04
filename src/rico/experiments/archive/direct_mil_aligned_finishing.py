"""Final bounded refinement of the positive cell-normalized aligned candidate."""
from __future__ import annotations
import argparse,os,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import numpy as np
from rico.experiments.archive import direct_mil_aligned_retune as t
c,d,h,f=t.c,t.d,t.h,t.f
PARENT_RUN='36527806787'
PARENT=Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_aligned_cell_norm')/(PARENT_RUN+'-1')

def prepare(args):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    args.out.mkdir(parents=True,exist_ok=False);(args.out/'code').mkdir()
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json');assert cloud['all_cloud_files_verified'];snap=GcsStageResultSnapshotRef(**cloud['snapshot'])
    provider=GcsProvider(args.out,t.s.a.BUCKET);prefix=f'experiments/direct_mil_press_graph/{PARENT_RUN}/'
    summary=c.panel.read_json(PARENT/'summary.json');selected={r['arm'] for r in summary['selected_rows']}
    wanted=[]
    for entry in provider.list_files(snap):
        rel=entry.path.removeprefix(prefix)
        if rel.startswith('active/') or any(rel.startswith('arms/'+arm+'/') for arm in selected) or rel in ('summary.json','protocol.json','normalization_contract.json','runner_verification.json','root/frame_contract.json'):wanted.append(entry)
    def one(entry):
        rel=entry.path.removeprefix(prefix);dst=args.out/('reference/'+rel if rel.startswith('arms/') or rel in ('summary.json','protocol.json','runner_verification.json') else rel)
        dst.parent.mkdir(parents=True,exist_ok=True)
        if (PARENT/rel).exists() and c.base.sha(PARENT/rel)==entry.sha256:shutil.copyfile(PARENT/rel,dst)
        else:provider.fetch_to_path(provider.file_ref(snap,entry.path),entry,dst)
        assert c.base.sha(dst)==entry.sha256
        return {'path':str(dst.relative_to(args.out)),'sha256':entry.sha256,'source':entry.path}
    with ThreadPoolExecutor(max_workers=6) as pool:receipts=list(pool.map(one,wanted))
    c.write(args.out/'source_receipts.json',{'snapshot':cloud['snapshot'],'files':receipts})
    for r in summary['selected_rows']:
        model=f.initialize(t.ROOT,r['seed']);folder=args.out/'reference/arms'/r['arm'];model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=True)['state_dict']);model.eval()
        pred,_=t.s.predict(model,t.context(args.out),.2,4.)
        for split in d.SPLITS:
            for key,value in c.load(folder/(split+'.npz')).items():np.testing.assert_array_equal(pred[split][key],value)
    c.write(args.out/'baseline_replay.json',{'verified':True,'maximum_absolute_error':0.,'parent_run':PARENT_RUN})
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'parent_run':PARENT_RUN,'parent_viper':cloud['snapshot'],
      'same_teacher_inputs_keys_and_targets':True,'same_fully_aligned_population':True,'valid_cell_normalization':True,'metric_lr_multiplier':3.,
      'static_curve':[14,16,18,20],'decay_curve':[16,20,24],'decay':'Multiply both student and metric LR by0.3 after epoch12; initial rates0.001/0.003',
      'selection':'Max three-seed mean HOLD with broad TUNE guardrail, identical configuration across seeds; HOLD development selection explicitly authorized.',
      'FIT_only_parameter_fitting':True,'FIT_plus_TUNE_refit':False,'HOLD_is_independent_test':False})

def run(args):
    rows=t.train_curve(args.out,25,.2,4.,(14,16,18,20),'fine_static',metric_lr_multiplier=3.)
    references={r['seed']:r for r in c.panel.read_json(args.out/'reference/summary.json')['selected_rows']}
    for r in rows:
        if r['student_epoch']==16:
            old=torch.load(args.out/'reference/arms'/references[r['seed']]['arm']/'model.pt',map_location='cpu',weights_only=True)['state_dict']
            new=torch.load(args.out/'arms'/r['arm']/'model.pt',map_location='cpu',weights_only=True)['state_dict']
            for k in old:assert torch.equal(old[k],new[k]),k
    rows+=t.train_curve(args.out,25,.2,4.,(16,20,24),'decay_after12',metric_lr_multiplier=3.,decay_after=12)
    for r in rows:r.update(teacher_retrained=False,student_retrained=True,cell_normalization='valid FIT cells',learning_rate_schedule='0.3 after epoch12' if r['phase']=='decay_after12' else 'constant',changed_components=['student_checkpoint']+(['learning_rate_schedule'] if r['phase']=='decay_after12' else []))
    t.evaluate_rows(args.out,rows);rankings=t.rank(rows);best=next(r for r in rankings if r['eligible'])
    c.write(args.out/'summary.json',{'selected':best,'rankings':rankings,'selected_rows':[r for r in rows if r['config']==best['config']],
      'aligned_root_mean_HOLD':.5887063997763065,'pre_alignment_mean_HOLD':t.OLD_MEAN,'gain_vs_aligned':best['mean_HOLD']-.5887063997763065,'gain_vs_pre_alignment':best['mean_HOLD']-t.OLD_MEAN,
      'all_completed_HOLD_arms_reported':True,'selection_uses_HOLD':True,'HOLD_is_independent_test':False})

def verify(args):
    t.verify(args,check_frame=False)
    report=c.panel.read_json(args.out/'runner_verification.json');report.update(baseline_epoch16_parameters_exact=True,normalization_contract=c.panel.read_json(args.out/'normalization_contract.json'));c.write(args.out/'runner_verification.json',report)

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','run','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();t.ROOT=args.out/'active'
    t.s.a.b.guard();c.base.seed_all(123460);d.PRESERVE_QUERY_CORE=True;c.a.frozen.representations=h.representations
    {'prepare':prepare,'run':run,'verify':verify}[args.phase](args)
if __name__=='__main__':main()
