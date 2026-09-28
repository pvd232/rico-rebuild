"""Compare teacher bag bootstrap with the adopted fresh recipe."""
from pathlib import Path
import json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summarize_donor_ridge_confirm import flatten,csv_write
ROOT=Path(__file__).resolve().parents[1];d=ROOT/'reports/teacher_bag_bootstrap_20260928'
read=lambda p:json.loads(p.read_text())
write=lambda p,v:p.write_text(json.dumps(v,indent=2)+'\n')
mean=lambda rows,key:statistics.mean(r[key] for r in rows)

def main():
 r=read(d/'results.json');old=read(ROOT/'reports/donor_ridge_combined_20260928/results.json');cell=read(d/'cell_diagnostics.json');oldcell=read(ROOT/'reports/graph_trust_groups_20260928/cell_diagnostics.json');pool=read(d/'cell_pool_audit.json')
 cloud=read(d/'cloud_results.ref.json');verify=read(d/'runner_verification.json');manifest=read(d/'model_manifest.json');gh=read(d/'github_run.json');assert verify['verified'] and cloud['all_cloud_files_verified']
 summaries={}
 for epoch in [16,32]:
  control={(x['teacher_seed'],x['student_seed']):x for x in old['rows'] if x['student_epoch']==epoch};rr=[x for x in r['rows'] if x['student_epoch']==epoch]
  pairs=[dict(teacher_seed=x['teacher_seed'],student_seed=x['student_seed'],hold=x['hold_PD'],tune=x['tune_PD'],hold_change=x['hold_PD']-control[x['teacher_seed'],x['student_seed']]['hold_PD'],tune_change=x['tune_PD']-control[x['teacher_seed'],x['student_seed']]['tune_PD']) for x in rr]
  summaries[str(epoch)]=dict(mean_HOLD=mean(pairs,'hold'),mean_TUNE=mean(pairs,'tune'),worst_HOLD=min(x['hold'] for x in pairs),best_HOLD=max(x['hold'] for x in pairs),mean_HOLD_change=mean(pairs,'hold_change'),mean_TUNE_change=mean(pairs,'tune_change'),HOLD_wins=sum(x['hold_change']>0 for x in pairs),TUNE_wins=sum(x['tune_change']>0 for x in pairs),pairs=pairs)
 logs=[];teachers=[]
 for p in sorted((d/'logs').glob('*.json')):
  z=read(p);logs.extend(dict(arm=z['arm'],**z['config'],**flatten(e)) for e in z['epochs'])
 for p in sorted((d/'teachers').glob('*/*/training.json')):teachers.extend(flatten(e) for e in read(p)['history'])
 csv_write(d/'student_loss_trajectories.csv',logs);csv_write(d/'teacher_loss_trajectories.csv',teachers)
 endpoints=[]
 for row in r['primary']['rows']:
  rec=next(z for z in manifest['checkpoints'] if z['config']==row['config']);key=f'teachers/d128/{row["teacher_seed"]}/keys.npy'
  endpoints.append(dict(**row,checkpoint=cloud['prefix']+rec['path'],checkpoint_sha256=rec['sha256'],teacher_keys=cloud['prefix']+key,teacher_keys_sha256=manifest['files_sha256'][key]))
 receipt=dict(status='Diagnostic-driven research follow-up; adopted recipe unchanged',source_commit=gh['headSha'],github_run=gh['url'],snapshot=cloud['snapshot'],prefix=cloud['prefix'],factory='rico.experiments.direct_mil_varpro_episodic.make_model',training_module='rico.experiments.direct_mil_teacher_bag_bootstrap',primary_checkpoints=endpoints,summary=summaries,checkpoints_replayed=verify['model_count'],max_replay_error=verify['max_error'],cloud_files_verified=cloud['files'],fresh_teacher_student_metric=True,old_predictor_supervision=False,ensembles=False,full_fading_teacher_anchor=True,canonical_fixed_inference_bags=True)
 write(d/'receipt.json',receipt);write(d/'decision.json',summaries)
 diag_keys=['split_cosine_mean','split_cosine_distance_median','distance_over_nearest_other_median','full_to_half_distance_mean','full_loo_coefficient_corr','half_loo_coefficient_corr','corr_drop','donor_kl_full_to_half']
 diag={name:{k:mean(c['teacher'],k) for k in diag_keys} for name,c in [('fixed',oldcell),('bootstrap',cell)]};write(d/'sensitivity_comparison.json',diag)
 fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
 for ax,(key,title) in zip(axes,[('split_cosine_mean','Half-bag key cosine'),('corr_drop','FIT LOO correlation drop'),('donor_kl_full_to_half','Donor-weight KL')]):
  ax.bar(['Fixed bags','Bootstrap training'],[diag[n][key] for n in ['fixed','bootstrap']],color=['#333333','#0072B2']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
 fig.suptitle('Same five FIT half-bag splits; means across two teacher seeds');fig.savefig(d/'sampling_sensitivity.png',dpi=170);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
 for ax,(key,title) in zip(axes,[('full_fit.alignment_raw','Student alignment'),('full_fit.reconstruction_raw','Student reconstruction MSE'),('gradient_probe.weighted_norms.reconstruction','Weighted reconstruction gradient')]):
  ax.plot(range(33),[mean([x for x in logs if x['epoch']==e],key) for e in range(33)]);ax.set(title=title,xlabel='Student epoch');ax.grid(alpha=.2)
 fig.savefig(d/'loss_trajectories.png',dpi=170);plt.close(fig)
 s=summaries['32'];lines=['# Teacher response-cell bootstrap follow-up','','Triggered by strong half-bag key sensitivity in the preceding graph screen. Train fresh teacher15/student32 with new same-size bootstrap bags each teacher epoch; keep full128 fading anchor, random donor withholding20%, student alignment1, ridge0.01 and auxiliary weight0.1. No added consistency loss or historical predictor supervision. Canonical fixed bags define final teacher keys.','',
 '| Recipe | Mean HOLD | Worst HOLD | Mean TUNE |','|---|---:|---:|---:|',
 f'| Current fixed-bag recipe | {old["primary"]["summary"]["combined"]["mean_HOLD"]:.9f} | {old["primary"]["summary"]["combined"]["worst_HOLD"]:.9f} | {old["primary"]["summary"]["combined"]["mean_TUNE"]:.9f} |',
 f'| Bootstrap teacher training | {s["mean_HOLD"]:.9f} | {s["worst_HOLD"]:.9f} | {s["mean_TUNE"]:.9f} |','',
 f'Mean HOLD change {s["mean_HOLD_change"]:+.9f}, {s["HOLD_wins"]}/4 wins. Mean TUNE change {s["mean_TUNE_change"]:+.9f}, {s["TUNE_wins"]}/4 wins. Two teachers crossed with two students, not an ensemble. Fixed32 primary and16 secondary; no best-epoch selection.','',
 'Bootstrap training improves the intended stability diagnostic: half-bag key cosine rises0.6831 to0.8106 and the FIT LOO correlation drop falls0.01983 to0.00985. Yet fixed32 HOLD decreases in all four seed pairs, with mean loss0.000595056; the fixed16 comparisons also lose all four pairs. Full-bag FIT retrieval correlation declines0.73786 to0.73337. This demonstrates a stability/performance tradeoff for this intervention, not that all sampling stabilization must fail. The design also changes access to the full FIT cell pool, so the loss cannot be assigned solely to bootstrap noise. Do not adopt it or add a stronger consistency loss on the strength of this result. Keep the existing fixed-bag recipe. No third-teacher extension is warranted by these outcomes.','','| Teacher | Student | HOLD | HOLD change | TUNE | TUNE change |','|---|---|---:|---:|---:|---:|']
 for x in s['pairs']:lines.append(f'| {x["teacher_seed"]} | {x["student_seed"]} | {x["hold"]:.9f} | {x["hold_change"]:+.9f} | {x["tune"]:.9f} | {x["tune_change"]:+.9f} |')
 lines+=['','## Sampling sensitivity','','| Training bags | Half-bag key cosine | Median split-key distance | Distance / nearest-other | Full FIT LOO corr | Half-bag FIT LOO corr | Corr drop | Donor KL |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for name,c in diag.items():lines.append('| '+name+' | '+' | '.join(f'{c[k]:.6f}' for k in ['split_cosine_mean','split_cosine_distance_median','distance_over_nearest_other_median','full_loo_coefficient_corr','half_loo_coefficient_corr','corr_drop','donor_kl_full_to_half'])+' |')
 lines+=['','These are FIT diagnostics on the same canonical selected-cell bags and splits. Half-bag stress does not directly estimate full-bag deployment error.','',
 '## Data and scope','',f'The source pool has {pool["fit_cells"]} FIT cells, versus {pool["canonical_selected_cells"]} canonical selected cells, for {pool["perturbations"]} perturbations. Canonical selected-cell reprojection maximum error is {pool["canonical_reprojection_max_error"]}. Original cell-count quantiles min/p10/median/p90/max: {pool["counts_quantiles"]}. Source residuals and labels are hash-verified. Exact per-epoch source-row draws are saved in cloud artifacts.','',
 'With-replacement sampling keeps the original bag count, including perturbations with fewer than192 cells. The experiment changes stochastic sampling and, where available, exposure to additional FIT cells together; it does not isolate their individual contributions. Teacher bank refresh uses the same sampled bags as live training each epoch. Final bank and student/inference inputs use canonical bags. Targets, preprocessing basis, identity features and decoder remain fixed.','',
 '## Receipt','',f'- [Run]({gh["url"]}); executed source `{gh["headSha"]}`.',f'- Cloud revision `{cloud["snapshot"]["revision"]}`.',f'- {verify["model_count"]} checkpoints replayed, maximum error {verify["max_error"]}; {cloud["files"]} verified cloud files.',
 '- [Checkpoint receipt](teacher_bag_bootstrap_20260928/receipt.json), [sensitivity comparison](teacher_bag_bootstrap_20260928/sensitivity_comparison.json), [sampling figure](teacher_bag_bootstrap_20260928/sampling_sensitivity.png).',
 '- [Student loss CSV](teacher_bag_bootstrap_20260928/student_loss_trajectories.csv), [teacher loss CSV](teacher_bag_bootstrap_20260928/teacher_loss_trajectories.csv), [loss figure](teacher_bag_bootstrap_20260928/loss_trajectories.png).',
 '- [Protocol and review](direct_mil_teacher_bag_bootstrap_protocol_2026-09-28.md). HOLD remains adaptive development data.']
 (ROOT/'reports/TEACHER_BAG_BOOTSTRAP_2026-09-28.md').write_text('\n'.join(lines).rstrip()+'\n')
 print('SUMMARY',json.dumps(summaries));print('SENSITIVITY',json.dumps(diag));print('POOL',json.dumps(pool))
if __name__=='__main__':main()
