"""FIT valid-cell normalization in the common restored response frame."""
from __future__ import annotations
import argparse,os,shutil
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_aligned_retune as t
c,d,h,f=t.c,t.d,t.h,t.f

def build_active(out):
    source=out/'root';active=out/'active'
    for rel in ('parent/fixed','parent/labels',f'identities/{f.MODE}',f'identities/{f.BASE}'):
        shutil.copytree(source/rel,active/rel)
    shutil.copyfile(source/'results.json',active/'results.json')
    x=c.load(source/'aligned_teacher_inputs.npz');old=x['new_bags'];valid=old[x['masks']].astype(np.float64)
    # This is an affine transform within the same saved64-D coefficient projection.
    mean=valid.mean(0,keepdims=True);std=np.maximum(valid.std(0,keepdims=True),1e-6)
    bags=((old.astype(np.float64)-mean)/std).astype(np.float32);bags[~x['masks']]=0.
    reconstructed=(bags.astype(np.float64)*std+mean).astype(np.float32)
    error=float(abs(reconstructed[x['masks']]-old[x['masks']]).max());assert error<2e-5,error
    c.save(active/'aligned_teacher_inputs.npz',**{**x,'new_bags':bags,'normalizer_mean_in_previous_coordinates':mean,'normalizer_std_in_previous_coordinates':std})
    c.write(out/'normalization_contract.json',{'same_restored_population':True,'FIT_cells':202537,'sampled_valid_cells':int(x['masks'].sum()),
      'same_cell_ids_masks_projection_encoder':True,'same_response_targets_and_donor_values':True,'teacher_cell_width':64,
      'normalizer_fitted_on':'Valid sampled FIT teacher cells only; no padding/TUNE/HOLD','roundtrip_max_error':error,
      'previous_scale':'FIT perturbation-level projected coefficient moments','new_scale':'FIT valid-cell coordinate moments',
      'previous_bag_valid_coordinate_std_min':float(std.min()),'previous_bag_valid_coordinate_std_max':float(std.max()),
      'previous_bag_valid_coordinate_std_median':float(np.median(std)),
      'bag_sha256':c.base.sha(active/'aligned_teacher_inputs.npz'),'FIT_plus_TUNE_refit':False})

def prepare(args):
    t.prepare(args);build_active(args.out)
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
      'root_run':t.RUN,'root_revision':t.REV,'intervention':'FIT valid-cell normalization only; teacher and student retrained',
      'teacher_epoch':25,'student_epochs':[12,16,24],'student_seeds':t.SEEDS,
      'conditional_followup':'If mean HOLD improves by >0.0002, test the already-positive metric LR multiplier3 with the same checkpoint curve.',
      'FIT_only_parameter_fitting':True,'FIT_plus_TUNE_refit':False,'HOLD_is_independent_test':False,
      'selection':'Same three-seed mean HOLD rule and broad mean TUNE guardrail; train=inference scorerT0.2,family4.'})

def run(args):
    t.ROOT=args.out/'active'
    d.train_teacher(t.ROOT,f.MODE,response_frame='rebuilt',teacher_inputs_path=t.ROOT/'aligned_teacher_inputs.npz')
    rows=t.train_curve(args.out,25,.2,4.,(12,16,24),'valid_cell_normalization')
    t.evaluate_rows(args.out,rows);rankings=t.rank(rows);eligible=[r for r in rankings if r['eligible']]
    if eligible and eligible[0]['mean_HOLD']>.5887063997763065+.0002:
        rows+=t.train_curve(args.out,25,.2,4.,(12,16,24),'valid_cell_normalization_metric003',metric_lr_multiplier=3.)
        t.evaluate_rows(args.out,rows);rankings=t.rank(rows);eligible=[r for r in rankings if r['eligible']]
    best=eligible[0] if eligible else rankings[0]
    c.write(args.out/'summary.json',{'selected':best,'rankings':rankings,'selected_rows':[r for r in rows if r['config']==best['config']],
      'aligned_root_mean_HOLD':.5887063997763065,'pre_alignment_mean_HOLD':t.OLD_MEAN,'gain_vs_aligned':best['mean_HOLD']-.5887063997763065,'gain_vs_pre_alignment':best['mean_HOLD']-t.OLD_MEAN,
      'all_completed_HOLD_arms_reported':True,'selection_uses_HOLD':True,'HOLD_is_independent_test':False})

def verify(args):
    f.check_frame(args.out/'root');t.ROOT=args.out/'active'
    x=c.load(t.ROOT/'aligned_teacher_inputs.npz');old=c.load(args.out/'root/aligned_teacher_inputs.npz')
    for key in ('cell_ids','masks','coefficient_encoder','response_basis','new_projection','fit_cell_ids','fit_cell_labels'):np.testing.assert_array_equal(x[key],old[key])
    normalized=((old['new_bags'].astype(np.float64)-x['normalizer_mean_in_previous_coordinates'])/x['normalizer_std_in_previous_coordinates']).astype(np.float32);normalized[~x['masks']]=0.
    np.testing.assert_array_equal(normalized,x['new_bags'])
    t.verify(args,check_frame=False)
    report=c.panel.read_json(args.out/'runner_verification.json');report.update(normalization_rebuilt_exactly=True,coefficient_frame_unchanged=True);c.write(args.out/'runner_verification.json',report)

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','run','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();t.ROOT=args.out/'root'
    t.s.a.b.guard();c.base.seed_all(123460);d.PRESERVE_QUERY_CORE=True;c.a.frozen.representations=h.representations
    # The normalizer changes the teacher, so the old epoch16 parameter-parity assertion
    # does not apply. Prediction replay remains mandatory in verify.
    {'prepare':prepare,'run':run,'verify':verify}[args.phase](args)
if __name__=='__main__':main()
