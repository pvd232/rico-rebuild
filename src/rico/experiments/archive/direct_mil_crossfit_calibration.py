"""Predeclared seven-arm OOF calibration, TUNE freeze, then HOLD evaluation."""
from __future__ import annotations
import argparse,hashlib,os,shutil
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_crossfit_train as t
b,c,R,WORK=t.b,t.c,t.R,t.WORK
SPECS={
 'reference':None,
 'OOF_historical':{'features':'coeff_control','alpha':1400.,'shrink':.58,'slopes':True},
 'OOF_no_slopes':{'features':'coeff_control','alpha':1400.,'shrink':.58,'slopes':False},
 'OOF_routes16':{'features':'coeff_routes_control','alpha':1400.,'shrink':.58,'slopes':False},
 'OOF_stronger_ridge':{'features':'coeff_control','alpha':14000.,'shrink':.58,'slopes':False},
 'OOF_lower_shrink':{'features':'coeff_control','alpha':1400.,'shrink':.20,'slopes':False},
 'OOF_coefficients_only':{'features':'coeff','alpha':1400.,'shrink':.58,'slopes':False},
 'OOF_slope_only':{'features':'none','alpha':None,'shrink':0.,'slopes':True},
}

def feature(coeff,controls,routes,spec):
 mode=spec['features'];blocks=[] if mode=='none' else [coeff]
 if 'routes' in mode:blocks.append(c.a.readout.route_apply(coeff,routes))
 if 'control' in mode:blocks.append(controls)
 return np.concatenate(blocks,1).astype(np.float32) if blocks else np.empty((len(coeff),0),np.float32)

def apply(x,prediction,state):
 xt=torch.as_tensor(x,device='cuda');mean=torch.as_tensor(state['mean'],device='cuda');std=torch.as_tensor(state['std'],device='cuda');design=torch.cat([(xt-mean)/std,torch.ones((len(x),1),device='cuda')],1)
 corrected=(torch.as_tensor(prediction,device='cuda')+float(state['shrink'])*(design@torch.as_tensor(state['beta'],device='cuda'))).cpu().numpy()
 return np.asarray(corrected*state['slope'],np.float32)

def fit(x,prediction,truth,spec):
 xt=torch.as_tensor(x,device='cuda');mean=xt.mean(0,keepdim=True);std=xt.std(0,unbiased=False,keepdim=True).clamp_min(1e-6);design=torch.cat([(xt-mean)/std,torch.ones((len(x),1),device='cuda')],1)
 residual=torch.as_tensor(np.asarray(truth,np.float32)-prediction,device='cuda')
 if spec['alpha'] is None:beta=torch.zeros((design.shape[1],truth.shape[1]),device='cuda')
 else:beta=torch.cholesky_solve(design.T@residual,torch.linalg.cholesky(design.T@design+spec['alpha']*torch.eye(design.shape[1],device='cuda')))
 corrected=(torch.as_tensor(prediction,device='cuda')+spec['shrink']*(design@beta)).cpu().numpy();slope=np.ones(truth.shape[1],np.float32)
 if spec['slopes']:slope=np.clip((np.sum(corrected*np.asarray(truth,np.float32),0)+10.)/(np.sum(corrected**2,0)+10.),.75,1.35).astype(np.float32)
 state={'mean':mean.cpu().numpy(),'std':std.cpu().numpy(),'beta':beta.cpu().numpy(),'slope':slope,'shrink':np.asarray(spec['shrink'])}
 np.testing.assert_array_equal(apply(x,prediction,state),corrected*slope);return state

def oof(seed,out):
 arrays=c.load(R/'response_targets.npz');shifts=c.load(R/'models/shifts.npz');perts=c.load(R/'descriptor.npz')['perts_fit'];n=len(perts);gene=np.empty((n,5000),np.float32);query=np.empty_like(gene);coverage=np.zeros(n,np.int64);sources=[]
 for fold in range(3):
  parent=WORK/f'fold{fold}';folder=parent/f'student{seed}';assert c.panel.read_json(folder/'verification.json')['maximum_absolute_error']==0.;val=c.load(parent/'response.npz')['validation_rows'];pred=c.load(folder/'oof.npz');np.testing.assert_array_equal(perts[val],pred['perts']);gene[val]=pred['gene_delta'];query[val]=pred['gene_delta_q_only'];coverage[val]+=1
  sources.append({'fold':fold,'oof_sha256':c.base.sha(folder/'oof.npz'),'response_sha256':c.base.sha(parent/'response.npz'),'result':c.panel.read_json(folder/'result.json')})
 assert (coverage==1).all() and np.isfinite(gene).all()
 # Only now map frozen OOF gene predictions into the calibrator's common frame.
 projection=c.pop.projector(arrays['decoder_rebuilt']);coeff=c.pop.project(gene-shifts['fit'],projection);qcoeff=c.pop.project(query-shifts['fit'],projection)
 c.save(out/f'oof_s{seed}.npz',perts=perts,gene_delta=gene,gene_delta_q_only=query,coefficients=coeff,coefficients_q_only=qcoeff)
 c.write(out/f'oof_s{seed}_diagnostics.json',{'sources':sources,'OOF_coefficient_row_correlation':float(c.panel.pearson_rows(coeff,arrays['rebuilt_fit']).mean()),
  'OOF_PD':float(c.panel.pearson_delta(gene,c.load(R/'labels/fit.npz')['gene_delta'])),'source_sha256':c.base.sha(out/f'oof_s{seed}.npz'),
  'distribution':{'OOF_prediction_RMS':float(np.sqrt(np.mean(gene**2))),'OOF_coefficient_RMS':float(np.sqrt(np.mean(coeff**2)))},
  'common_frame_scope':'calibrator only, fitted on full FIT after all fold predictions frozen; never used to fit fold upstream models','training_size_mismatch':True})
 return c.load(out/f'oof_s{seed}.npz')

def fit_panel(args):
 b.guard();args.out.mkdir(parents=True,exist_ok=True)
 if args.confirm:
  initial=c.panel.read_json(Path(args.confirm)/'tune_freeze.json');assert initial['promotion_gate_passed'];selected=initial['selected'];modes=['reference',selected];seeds=(123461,123462)
 else:modes=list(SPECS);seeds=(123460,)
 arrays=c.load(R/'response_targets.npz');routes=c.load(R/'models/routes16.npz');controls={s:c.load(R/'controls'/(s+'.npz'))['current_control'] for s in c.a.SPLITS};truth={s:c.load(R/'labels'/(s+'.npz'))['gene_delta'] for s in ('fit','tune')};rows=[]
 for seed in seeds:
  oo=oof(seed,args.out);upstream=f'descriptor_student_teacher10_s{seed}';folder=R/'upstream'/upstream;parent=c.panel.read_json(folder/'tune_result.json');pred={s:c.load(folder/(s+'.npz')) for s in c.a.SPLITS}
  for mode in modes:
   spec=SPECS[mode];arm=f'{mode}_s{seed}';dest=args.out/'arms'/arm;dest.mkdir(parents=True,exist_ok=True);state=None
   if spec is not None:
    x=feature(oo['coefficients'],controls['fit'],routes,spec);state=fit(x,oo['gene_delta'],truth['fit'],spec);c.save(dest/'calibration.npz',**state)
   result={}
   for split in ('tune','hold'):
    result[split]={suffix:pred[split]['gene_delta'+suffix] if state is None else apply(feature(pred[split]['coefficients'+suffix],controls[split],routes,spec),pred[split]['gene_delta'+suffix],state) for suffix in ('','_q_only')}
    c.save(dest/(split+'.npz'),perts=pred[split]['perts'],gene_delta=result[split][''],gene_delta_q_only=result[split]['_q_only'])
   pd=float(c.panel.pearson_delta(result['tune'][''],truth['tune']));assert mode!='reference' or pd==parent['tune_PD']
   row={**{k:parent[k] for k in ('collapse','retrieval','loss_terms','coefficient_row_correlation','teacher_alignment_fit','teacher_alignment_tune','history') if k in parent},
    'arm':arm,'mode':mode,'seed':seed,'spec':spec,'TUNE_PD':pd,'baseline_TUNE_PD':parent['tune_PD'],'delta_TUNE':pd-parent['tune_PD'],
    'upstream_checkpoint_sha256':parent['checkpoint_sha256'],'upstream_source_commit':parent['source_commit'],'upstream_github_run_id':parent['github_run_id'],
    'calibration_sha256':None if state is None else c.base.sha(dest/'calibration.npz'),'HOLD_prediction_sha256':c.base.sha(dest/'hold.npz'),
    'changed_components':[] if state is None else ['FIT-fold calibration training predictions','final readout'],'production_student_retrained':False,'OOF_students_retrained':spec is not None,
    'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],'OOF_predictions_sha256':c.base.sha(args.out/f'oof_s{seed}.npz'),
    'legality':{'FIT_used_for_fitting':spec is not None,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,'controls_frozen':True},
    'diagnostic_scope':'Student/coefficients/donor diagnostics are inherited unchanged; OOF diagnostics recorded separately'}
   c.write(dest/'tune_result.json',row);rows.append(row);print('CROSSFIT_CAL_TUNE',arm,pd,row['delta_TUNE'],flush=True)
 c.write(args.out/'tune_records.json',rows)
 ranking=sorted([r for r in rows if r['mode']!='reference'],key=lambda r:r['TUNE_PD'],reverse=True);best=ranking[0]
 if args.confirm:
  old=c.panel.read_json(Path(args.confirm)/'tune_records.json');selected=initial['selected'];combined=[r for r in old if r['mode'] in ('reference',selected)]+rows
  means={mode:float(np.mean([r['TUNE_PD'] for r in combined if r['mode']==mode])) for mode in ('reference',selected)};win=max(means,key=means.get)
  freeze={'selected':win,'mean_TUNE':means,'promotion_gate_passed':win!='reference','canonical_selection':selected,'confirmation_scope':'preselected arm vs baseline; no new variants'}
 else:freeze={'selected':best['mode'] if best['delta_TUNE']>=.0002 else 'reference','best_tested_mode':best['mode'],'best_delta_TUNE':best['delta_TUNE'],'promotion_gate_passed':best['delta_TUNE']>=.0002,'threshold':.0002}
 freeze.update(all_predictions_frozen=True,HOLD_truth_opened_for_new_arms=False,prediction_hashes={r['arm']:r['HOLD_prediction_sha256'] for r in rows},source_commit=os.environ['GITHUB_SHA'],github_run_id=os.environ['GITHUB_RUN_ID'])
 c.write(args.out/'tune_freeze.json',freeze);print('CROSSFIT_CAL_FREEZE',freeze,flush=True)

def evaluate(args):
 b.guard();freeze=c.panel.read_json(args.out/'tune_freeze.json');rows=c.panel.read_json(args.out/'tune_records.json');truth=c.load(R/'labels/hold.npz')
 for r in rows:
  p=args.out/'arms'/r['arm']/'hold.npz';assert c.base.sha(p)==freeze['prediction_hashes'][r['arm']];z=c.load(p);np.testing.assert_array_equal(z['perts'],truth['perts']);up=c.load(R/'upstream'/f"descriptor_student_teacher10_s{r['seed']}"/'hold.npz')
  pd=lambda v,y:float(c.panel.pearson_delta(v,y));r.update(Step02_HOLD_PD=pd(up['gene_delta'],truth['gene_delta']),Step03_HOLD_PD=pd(z['gene_delta'],truth['gene_delta']),original_truth_HOLD_PD=pd(z['gene_delta'],truth['current_gene_delta']),query_only_HOLD_PD=pd(z['gene_delta_q_only'],truth['gene_delta']))
  r['delta_HOLD']=r['Step03_HOLD_PD']-r['Step02_HOLD_PD'];r['selected_by_TUNE']=r['mode']==freeze['selected'];print('CROSSFIT_CAL_HOLD',r['arm'],r['TUNE_PD'],r['Step03_HOLD_PD'],r['delta_HOLD'],flush=True)
 folds=[]
 for seed in sorted({r['seed'] for r in rows}):
  for k in range(3):
   folder=WORK/f'fold{k}/student{seed}';row=c.panel.read_json(folder/'result.json');z=c.load(folder/'hold.npz');np.testing.assert_array_equal(z['perts'],truth['perts']);row.update(Step02_HOLD_PD=pd(z['gene_delta'],truth['gene_delta']),Step03_HOLD_PD=pd(z['gene_delta'],truth['gene_delta']),query_only_HOLD_PD=pd(z['gene_delta_q_only'],truth['gene_delta']),selected=False)
   folds.append(row);print('CROSSFIT_FOLD_HOLD',k,seed,row['TUNE_PD'],row['Step02_HOLD_PD'],flush=True)
 c.write(args.out/'fold_results.json',folds);c.write(args.out/'results.json',rows)
 lines=['| Arm | TUNE PD | Step02 HOLD | Step03 HOLD | Delta HOLD |','|---|---:|---:|---:|---:|']
 for r in rows:lines.append(f"| {r['arm']} | {r['TUNE_PD']:.9f} | {r['Step02_HOLD_PD']:.9f} | {r['Step03_HOLD_PD']:.9f} | {r['delta_HOLD']:+.9f} |")
 (args.out/'results.md').write_text('\n'.join(lines)+'\n')

def verify(args):
 b.guard();rows=c.panel.read_json(args.out/'results.json');routes=c.load(R/'models/routes16.npz');controls={s:c.load(R/'controls'/(s+'.npz'))['current_control'] for s in ('tune','hold')}
 for r in rows:
  folder=args.out/'arms'/r['arm'];state=None if r['calibration_sha256'] is None else c.load(folder/'calibration.npz')
  for split in ('tune','hold'):
   source=c.load(R/'upstream'/f"descriptor_student_teacher10_s{r['seed']}"/(split+'.npz'));saved=c.load(folder/(split+'.npz'))
   for suffix in ('','_q_only'):
    pred=source['gene_delta'+suffix] if state is None else apply(feature(source['coefficients'+suffix],controls[split],routes,r['spec']),source['gene_delta'+suffix],state);np.testing.assert_array_equal(pred,saved['gene_delta'+suffix])
 c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'no_fitting_or_response_truth_used':True,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=('fit_panel','evaluate','verify'));p.add_argument('--out',type=Path,required=True);p.add_argument('--confirm');args=p.parse_args();globals()[args.phase](args)
if __name__=='__main__':main()
