"""Summarize matched donor confirmation and FIT-calibrated reconstruction."""
from pathlib import Path
import csv,json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text())
write=lambda p,r:p.write_text(json.dumps(r,indent=2)+'\n')
mean=lambda rows,key:statistics.mean(r[key] for r in rows)

def flatten(d,prefix=''):
 out={}
 for k,v in d.items():
  key=prefix+k
  if isinstance(v,dict):out.update(flatten(v,key+'.'))
  elif isinstance(v,(str,int,float,bool)) or v is None:out[key]=v
 return out

def csv_write(path,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)

def summary(rows,epoch):
 chosen=[r for r in rows if r['student_epoch']==epoch];result={}
 base={(r['teacher_seed'],r['student_seed']):r for r in chosen if r['variant']=='baseline'}
 for v in sorted({r['variant'] for r in chosen}):
  rr=[r for r in chosen if r['variant']==v]
  pairs=[dict(teacher_seed=r['teacher_seed'],student_seed=r['student_seed'],hold=r['hold_PD'],tune=r['tune_PD'],
              hold_delta=r['hold_PD']-base[r['teacher_seed'],r['student_seed']]['hold_PD'],
              tune_delta=r['tune_PD']-base[r['teacher_seed'],r['student_seed']]['tune_PD']) for r in rr]
  result[v]=dict(n=len(rr),mean_HOLD=mean(rr,'hold_PD'),worst_HOLD=min(r['hold_PD'] for r in rr),best_HOLD=max(r['hold_PD'] for r in rr),
      mean_TUNE=mean(rr,'tune_PD'),mean_HOLD_change=mean(pairs,'hold_delta'),mean_TUNE_change=mean(pairs,'tune_delta'),
      paired_HOLD_wins=sum(r['hold_delta']>0 for r in pairs),paired_TUNE_wins=sum(r['tune_delta']>0 for r in pairs),pairs=pairs)
 return result

def artifacts(folder):
 d=ROOT/'reports'/folder;r=read(d/'results.json');cloud=read(d/'cloud_results.ref.json');verify=read(d/'runner_verification.json');manifest=read(d/'model_manifest.json');run=read(d/'github_run.json')
 assert verify['verified'] and cloud['all_cloud_files_verified']
 losses=[];teachers=[]
 for f in sorted((d/'logs').glob('*.json')):
  obj=read(f)
  for e in obj['epochs']:losses.append(dict(arm=obj['arm'],**obj['config'],**flatten(e)))
 for f in sorted((d/'teachers').glob('*/*/training.json')):
  for e in read(f)['history']:teachers.append(flatten(e))
 csv_write(d/'student_loss_trajectories.csv',losses);csv_write(d/'teacher_loss_trajectories.csv',teachers)
 means=[]
 for v in sorted({r['variant'] for r in losses}):
  for epoch in range(33):
   rr=[r for r in losses if r['variant']==v and r['epoch']==epoch]
   row=dict(variant=v,epoch=epoch,runs=len(rr))
   for key in rr[0]:
    if key.startswith(('full_fit.','gradient_probe.','minibatch.')) and all(isinstance(r.get(key),(int,float)) for r in rr):row[key]=mean(rr,key)
   means.append(row)
 csv_write(d/'mean_student_loss_trajectories.csv',means)
 fig,axes=plt.subplots(2,3,figsize=(13.8,7.2),layout='constrained')
 panels=[('full_fit.alignment_raw','Alignment: raw cosine loss'),('full_fit.reconstruction_raw','Reconstruction: raw standardized MSE'),
         ('full_fit.reconstruction_weighted','Reconstruction: weighted MSE'),('gradient_probe.weighted_norms.alignment','Alignment: shared gradient norm'),
         ('gradient_probe.weighted_norms.reconstruction','Reconstruction: shared gradient norm'),('gradient_probe.weighted_norms.response','Response: shared gradient norm')]
 if not any(r['variant']=='varpro' for r in losses):
  panels=[('full_fit.alignment_raw','Alignment: raw cosine loss'),('full_fit.retrieval_coefficient','Retrieval: coefficient MSE'),
          ('full_fit.retrieval_correlation_raw','Retrieval: correlation loss'),('gradient_probe.weighted_norms.alignment','Alignment: shared gradient norm'),
          ('gradient_probe.weighted_norms.response','Response: shared gradient norm'),('full_fit.total','Full-memory reference objective')]
 for ax,(key,title) in zip(axes.flat,panels):
  for v in sorted({r['variant'] for r in means}):
   rr=[r for r in means if r['variant']==v]
   if 'reconstruction' in key and v!='varpro':continue
   ax.plot([r['epoch'] for r in rr],[r.get(key,0.) for r in rr],label=v,lw=1.8,color={'baseline':'#333333','varpro':'#0072B2','episodic':'#D55E00'}[v])
  ax.set(title=title,xlabel='Student epoch');ax.grid(alpha=.2)
 axes[0,0].legend();fig.suptitle(folder+': means across separate single-model runs',fontsize=11)
 fig.savefig(d/'loss_trajectories.png',dpi=160);fig.savefig(d/'loss_trajectories.svg');plt.close(fig)
 svg=d/'loss_trajectories.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
 endpoints=[]
 for row in r['primary']['rows']:
  rec=next(x for x in manifest['checkpoints'] if x['config']==row['config']);keys=f'teachers/d128/{row["teacher_seed"]}/keys.npy'
  endpoints.append(dict(**row,checkpoint=cloud['prefix']+rec['path'],checkpoint_sha256=rec['sha256'],teacher_keys=cloud['prefix']+keys,teacher_keys_sha256=manifest['files_sha256'][keys]))
 receipt=dict(status='Research only; frozen go-forward pointer unchanged',source_commit=run['headSha'],github_run=run['url'],snapshot=cloud['snapshot'],prefix=cloud['prefix'],
   factory='rico.experiments.direct_mil_varpro_episodic.make_model',wrapper='rico.experiments.direct_mil_donor_ridge_confirm',
   teacher_epochs=15,student_epochs=32,full_teacher_anchor='128D; 1 through5, linearly to.1 at15',student_alignment=1.,
   fresh_teacher_student_and_metric=True,old_model_supervision=False,ensembles=False,calibration_uses_historical_embeddings_for_diagnostics_only=True,
   single_predictor=True,decoder_used_at_inference=False,protocol='protocol.json',primary_checkpoints=endpoints,
   replay_models=verify['model_count'],replay_max_error=verify['max_error'],cloud_files_verified=cloud['files'])
 write(d/'receipt.json',receipt)
 return r,receipt,means

def main():
 old=read(ROOT/'reports/varpro_episodic_20260928/results.json')
 confirm,receipt,donor_losses=artifacts('donor_confirm_20260928')
 rows=[r for r in old['rows'] if r['variant'] in ('baseline','episodic')]+confirm['rows']
 cal=read(ROOT/'reports/donor_confirm_20260928/ridge_calibration.json')
 data=dict(confirmation=summary(confirm['rows'],32),aggregate=summary(rows,32),aggregate_secondary=summary(rows,16),calibration={k:v for k,v in cal.items() if k not in ('rows','source_files_sha256')})
 extra=None
 if (ROOT/'reports/ridge_calibrated_20260928/results.json').exists():
  ridge,rreceipt,ridge_losses=artifacts('ridge_calibrated_20260928');data['ridge']=summary(ridge['rows'],32);data['ridge_secondary']=summary(ridge['rows'],16);extra=(ridge,rreceipt,ridge_losses)
 write(ROOT/'reports/donor_ridge_confirmation_summary_20260928.json',data)
 fig,ax=plt.subplots(figsize=(7.5,4.5),layout='constrained')
 rr=sorted((float(k),v) for k,v in cal['mean_cv_by_ridge'].items());ax.semilogx([x for x,y in rr],[y for x,y in rr],marker='o',label='Decoder CV MSE')
 ax.axhline(cal['intercept_cv_mse'],color='#777777',ls='--',label='Training-fold intercept')
 ax.axvline(1e-4,color='#aa5555',ls=':',label='Original ridge')
 ax.axvline(cal['selected_ridge'],color='#227744',ls=':',label='Selected ridge')
 ax.set(xlabel='Covariance-normalized ridge',ylabel='FIT decoder-only CV MSE',title='Four baseline states, two fivefold partitions');ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.savefig(ROOT/'reports/donor_confirm_20260928/ridge_calibration.png',dpi=170);plt.close(fig)
 lines=['# Donor confirmation and FIT-calibrated reconstruction','','This is an exploratory extension: the previous +0.0002 donor confirmation gate was not met. The full 128D teacher anchor still fades from 1 to 0.1; teacher epoch 15 and student epoch 32 are fixed. All new teacher/student/metric states are freshly initialized. Targets are observed FIT responses. No ensembles or historical predictor supervision. Historical student states are used only in a separate FIT readout calibration process; only a scalar ridge crosses into fresh training. The authoritative frozen pointer is unchanged.','', '## Donor withholding','',
 '| Panel | Variant | Mean HOLD | Worst HOLD | Mean TUNE | HOLD change | Wins |','|---|---|---:|---:|---:|---:|---:|']
 for panel in ['confirmation','aggregate']:
  for v,s in data[panel].items():lines.append(f'| {panel} | {v} | {s["mean_HOLD"]:.9f} | {s["worst_HOLD"]:.9f} | {s["mean_TUNE"]:.9f} | {s["mean_HOLD_change"]:+.9f} | {s["paired_HOLD_wins"]}/{s["n"]} |')
 lines+=['','| Teacher | Student | Baseline HOLD | Withholding HOLD | HOLD change | TUNE change |','|---|---|---:|---:|---:|---:|']
 base={(r['teacher_seed'],r['student_seed']):r for r in data['aggregate']['baseline']['pairs']}
 for r in data['aggregate']['episodic']['pairs']:
  b=base[r['teacher_seed'],r['student_seed']];lines.append(f'| {r["teacher_seed"]} | {r["student_seed"]} | {b["hold"]:.9f} | {r["hold"]:.9f} | {r["hold_delta"]:+.9f} | {r["tune_delta"]:+.9f} |')
 lines+=['','Donor withholding improves both new student seeds on HOLD and TUNE. Across all three teachers, all six matched pairs improve both metrics at the fixed32 endpoint; all six also improve both at16. The aggregate HOLD gain is +0.000088833 and TUNE gain +0.000076123. This supports retaining donor withholding as a modest research improvement, while the three-teacher mean0.578638345 remains0.001361655 below0.58. It does not justify a claim of reaching the target or broad robustness.','','The aggregate combines scores from six separate models; it does not average their predictions. Three teacher seeds remain a small panel. Only the third-teacher comparisons are new; the first four comparisons are the prior exploratory screen. HOLD is adaptive development data.','', '## FIT-only ridge calibration','',
 f'Selected ridge: **{cal["selected_ridge"]}**, compared with the original 1e-4. Original CV MSE {cal["original_cv_mse"]:.9f}; selected {cal["selected_cv_mse"]:.9f}; training-fold intercept {cal["intercept_cv_mse"]:.9f}. Selected decoder beats the intercept in {cal["paired_intercept_wins"]}/4 baseline states. Fresh-training gate passed: {cal["qualifies_for_fresh_training"]}.','',
 'The grid uses two fixed fivefold partitions of FIT and the four baseline student32 embeddings. No HOLD/TUNE arrays or scores are accessed by calibration. Embeddings and fixed upstream preprocessing already saw FIT: this is readout-only calibration, not unbiased validation of the whole model. The ridge is selected adaptively within these diagnostic folds.','',
 '| Ridge | Mean CV MSE |','|---:|---:|']
 for x,y in rr:lines.append(f'| {x:g} | {y:.9f} |')
 if extra:
  ridge,rreceipt,ridge_losses=extra
  lines+=['','## Fresh training with calibrated ridge','','| Variant | Mean HOLD | Worst HOLD | Mean TUNE | HOLD change | Wins |','|---|---:|---:|---:|---:|---:|']
  for v,s in data['ridge'].items():lines.append(f'| {v} | {s["mean_HOLD"]:.9f} | {s["worst_HOLD"]:.9f} | {s["mean_TUNE"]:.9f} | {s["mean_HOLD_change"]:+.9f} | {s["paired_HOLD_wins"]}/{s["n"]} |')
  lines+=['','The 100-fold stronger ridge fixes the poor decoder-only CV result in this diagnostic, but contributes little to the deployed retrieval predictor. Mean HOLD improves only0.000018341, with3/4 wins, while TUNE declines in all four pairs. At the same calibrated ridge, reconstruction training improves fivefold decoder MSE from0.952585874 to0.951510048, a small incremental change. The weighted reconstruction gradient at32 is0.006260737 versus0.229821555 for alignment; it is much smaller than with the original weak ridge. That may limit its effect, but gradient magnitude alone does not establish the cause. Reconstruction weight stayed0.1 by protocol. I would park this auxiliary objective at its tested strength and retain donor withholding; no combined arm or additional strength search was run.','','| Epoch | Raw alignment | Raw reconstruction | Weighted reconstruction | Weighted ridge penalty | Weighted alignment gradient | Weighted reconstruction gradient |','|---|---:|---:|---:|---:|---:|---:|']
  for epoch in (0,16,32):
   row=next(r for r in ridge_losses if r['variant']=='varpro' and r['epoch']==epoch)
   fields=['full_fit.alignment_raw','full_fit.reconstruction_raw','full_fit.reconstruction_weighted','full_fit.decoder_ridge_weighted','gradient_probe.weighted_norms.alignment','gradient_probe.weighted_norms.reconstruction']
   lines.append(f'| {epoch} | '+' | '.join(f'{row[k]:.9f}' for k in fields)+' |')
  lines+=['','| Variant | Epoch | Optimal FIT MSE | Decoder-only fivefold MSE | Ridge penalty |','|---|---:|---:|---:|---:|']
  for variant in ['baseline','varpro']:
   for epoch in [0,16,32]:
    ds=[r['decoder_diagnostic'] for r in ridge['rows'] if r['variant']==variant and r['student_epoch']==epoch]
    lines.append(f'| {variant} | {epoch} | '+' | '.join(f'{mean(ds,k):.9f}' for k in ['optimal_fit_mse','fivefold_fit_mse','ridge_penalty'])+' |')
  lines+=['','The post-training diagnostic uses the first fivefold partition at the fixed selected ridge for both variants. It shares the calibration limitations. Weighted reconstruction in the preceding table is MSE only; the weighted ridge penalty is also included in the actual training objective. Gradient probes evaluate the fixed128 FIT queries using the decoder fitted on all FIT; actual reconstruction updates use all FIT.','']
 lines+=['','## Receipts and checks','','Fixed epoch-32 endpoint, with epoch 16 reported in the machine-readable summary. No best-epoch selection. Every saved checkpoint was replayed in a fresh process, including loss/readout/prediction checks; cloud files were verified individually. Third-teacher historical baseline reproduction is not applicable: it has no earlier full fading-anchor baseline. Fresh initialization and replay are verified. The two-teacher ridge baseline exactly reproduces the historical baseline metrics.','']
 for folder,rec in [('donor_confirm_20260928',receipt)]+([('ridge_calibrated_20260928',extra[1])] if extra else []):
  lines += [f'### {folder}','',f'- [Run]({rec["github_run"]}), executed source `{rec["source_commit"]}`.',f'- Cloud revision `{rec["snapshot"]["revision"]}`.',f'- Checkpoints {rec["replay_models"]}; replay max error {rec["replay_max_error"]}; verified cloud files {rec["cloud_files_verified"]}.',f'- [Exact checkpoint receipts]({folder}/receipt.json), [protocol]({folder}/protocol.json), [student loss logs]({folder}/student_loss_trajectories.csv), [teacher loss logs]({folder}/teacher_loss_trajectories.csv), [loss figure]({folder}/loss_trajectories.png).','']
 (ROOT/'reports/DONOR_AND_RIDGE_CONFIRMATION_2026-09-28.md').write_text('\n'.join(lines).rstrip()+'\n')
 print(json.dumps(data,indent=2))
if __name__=='__main__':main()
