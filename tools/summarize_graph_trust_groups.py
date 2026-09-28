"""Archive interpretation and loss/gate/cell diagnostics for the graph screen."""
from pathlib import Path
import json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summarize_donor_ridge_confirm import flatten,csv_write
ROOT=Path(__file__).resolve().parents[1];d=ROOT/'reports/graph_trust_groups_20260928'
read=lambda p:json.loads(p.read_text())
write=lambda p,v:p.write_text(json.dumps(v,indent=2)+'\n')
mean=lambda rows,key:statistics.mean(r[key] for r in rows)

def main():
 result=read(d/'results.json');pre=read(d/'preflight.json');cell=pre['cell_diagnostics'];verify=read(d/'runner_verification.json');cloud=read(d/'cloud_results.ref.json');manifest=read(d/'model_manifest.json');gh=read(d/'github_run.json')
 assert verify['verified'] and cloud['all_cloud_files_verified']
 summaries={}
 for epoch in [16,32]:
  rr=[r for r in result['rows'] if r['student_epoch']==epoch];control={(r['teacher_seed'],r['student_seed']):r for r in rr if r['variant']=='reference'}
  summary={}
  for v in ['reference','trust_gate','group_mask']:
   rows=[r for r in rr if r['variant']==v];pairs=[dict(teacher_seed=r['teacher_seed'],student_seed=r['student_seed'],HOLD=r['hold_PD'],TUNE=r['tune_PD'],HOLD_change=r['hold_PD']-control[r['teacher_seed'],r['student_seed']]['hold_PD'],TUNE_change=r['tune_PD']-control[r['teacher_seed'],r['student_seed']]['tune_PD']) for r in rows]
   summary[v]=dict(mean_HOLD=mean(rows,'hold_PD'),mean_TUNE=mean(rows,'tune_PD'),worst_HOLD=min(r['hold_PD'] for r in rows),best_HOLD=max(r['hold_PD'] for r in rows),mean_HOLD_change=mean(pairs,'HOLD_change'),mean_TUNE_change=mean(pairs,'TUNE_change'),HOLD_wins=sum(r['HOLD_change']>0 for r in pairs),TUNE_wins=sum(r['TUNE_change']>0 for r in pairs),pairs=pairs)
  for v,s in summary.items():s['qualifies_for_confirmation']=v!='reference' and s['mean_HOLD_change']>=.0002 and s['HOLD_wins']>=3 and s['worst_HOLD']>=summary['reference']['worst_HOLD']-.0001
  summaries[str(epoch)]=summary
 logs=[];teachers=[]
 for p in sorted((d/'logs').glob('*.json')):
  x=read(p);logs.extend(dict(arm=x['arm'],**x['config'],**flatten(e)) for e in x['epochs'])
 for p in sorted((d/'teachers').glob('*/*/training.json')):teachers.extend(flatten(e) for e in read(p)['history'])
 csv_write(d/'student_loss_trajectories.csv',logs);csv_write(d/'teacher_loss_trajectories.csv',teachers)
 means=[]
 for v in ['reference','trust_gate','group_mask']:
  for epoch in range(33):
   rr=[r for r in logs if r['variant']==v and r['epoch']==epoch];row=dict(variant=v,epoch=epoch)
   for key in rr[0]:
    if key.startswith(('full_fit.','minibatch.','gradient_probe.','mask_stats.','gate.')) and all(isinstance(r.get(key),(float,int)) for r in rr):row[key]=mean(rr,key)
   means.append(row)
 csv_write(d/'mean_student_loss_trajectories.csv',means)
 colors={'reference':'#333333','trust_gate':'#0072B2','group_mask':'#D55E00'}
 fig,axes=plt.subplots(2,3,figsize=(14,7.5),layout='constrained')
 panels=[('full_fit.alignment_raw','Alignment: raw cosine loss'),('full_fit.reconstruction_raw','Reconstruction: standardized MSE'),('full_fit.reconstruction_weighted','Reconstruction: weighted MSE'),('gradient_probe.weighted_norms.alignment','Alignment gradient norm'),('gradient_probe.weighted_norms.reconstruction','Reconstruction gradient norm'),('gradient_probe.weighted_norms.response','Response gradient norm')]
 for ax,(key,title) in zip(axes.flat,panels):
  for v in colors:
   rr=[r for r in means if r['variant']==v];ax.plot([r['epoch'] for r in rr],[r[key] for r in rr],label=v,color=colors[v],lw=1.7)
  ax.set(title=title,xlabel='Student epoch');ax.grid(alpha=.2)
 axes[0,0].legend();fig.suptitle('Four separate runs per arm; full fading anchor; calibrated ridge retained')
 fig.savefig(d/'loss_trajectories.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
 rr=[r for r in means if r['variant']=='trust_gate'];epochs=[r['epoch'] for r in rr]
 for key,label in [('gate.shared_base','Shared baseline'),('gate.full_root.mean','Full-memory root'),('gate.masked_root.mean','Masked root')]:axes[0].plot(epochs,[r[key] for r in rr],label=label)
 axes[0].set(title='Learned graph mixing',xlabel='Student epoch',ylabel='Mean alpha');axes[0].legend(fontsize=8)
 for ax,(key,title) in zip(axes[1:],[('mask_stats.ppi_edge_both_hidden','PPI-edge co-withholding'),('mask_stats.knn16_surviving_fraction','Nearest16 surviving fraction')]):
  for v in colors:
   rr=[r for r in means if r['variant']==v and r['epoch']>0];ax.plot([r['epoch'] for r in rr],[r[key] for r in rr],label=v,color=colors[v])
  ax.set(title=title,xlabel='Student epoch');ax.legend(fontsize=8)
 for ax in axes:ax.grid(alpha=.2)
 fig.savefig(d/'gate_and_mask_diagnostics.png',dpi=170);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
 rel=cell['mean_coordinate_reliability'];axes[0].bar(range(1,65),rel,color=['#D55E00' if x<.5 else '#0072B2' for x in rel]);axes[0].axhline(.5,color='black',ls='--',lw=1)
 axes[0].set(xlabel='Response coordinate',ylabel='Split-half reliability',title='FIT response64 reliability')
 for seed in sorted({r['teacher_seed'] for r in cell['teacher']}):
  rr=[r for r in cell['teacher'] if r['teacher_seed']==seed];axes[1].plot([r['repeat']+1 for r in rr],[r['split_cosine_distance_median'] for r in rr],marker='o',label=str(seed))
 axes[1].axhline(.02,color='black',ls='--',lw=1);axes[1].set(xlabel='Independent split',ylabel='Median 1 - cosine',title='Teacher key sensitivity to half-bag sampling');axes[1].legend(title='Teacher seed')
 fig.savefig(d/'cell_diagnostics.png',dpi=170);plt.close(fig)
 endpoints=[]
 for row in result['primary']['rows']:
  rec=next(r for r in manifest['checkpoints'] if r['config']==row['config']);keys=f'teachers/d128/{row["teacher_seed"]}/keys.npy'
  endpoints.append(dict(**row,checkpoint=cloud['prefix']+rec['path'],checkpoint_sha256=rec['sha256'],teacher_keys=cloud['prefix']+keys,teacher_keys_sha256=manifest['files_sha256'][keys]))
 receipt=dict(status='Research screen; adopted recipe unchanged',source_commit=gh['headSha'],github_run=gh['url'],factory='rico.experiments.direct_mil_graph_trust_groups.make_model',snapshot=cloud['snapshot'],prefix=cloud['prefix'],primary_epoch=32,teacher_epoch=15,full_fading_anchor=True,ridge=.01,reconstruction_weight=.1,donor_fraction=.2,old_predictor_supervision=False,ensembles=False,primary_checkpoints=endpoints,checkpoints_replayed=verify['model_count'],max_replay_error=verify['max_error'],cloud_files_verified=cloud['files'])
 write(d/'receipt.json',receipt);write(d/'decision.json',dict(primary=summaries['32'],secondary=summaries['16'],teacher_resampling_signal=cell['teacher_resampling_signal'],reliability_scaling_signal=cell['reliability_scaling_signal']))
 lines=['# Graph trust gate and PPI-group withholding screen','','All arms use the current fresh recipe: full128 teacher anchor1 through5 fading to0.1 at15, frozen teacher, student32, full alignment1, donor masking20%, exact reconstruction ridge0.01 and weight0.1. Two teacher seeds crossed with two student seeds; no ensembles or historical predictor supervision.','',
 '| Arm | Mean HOLD | Worst HOLD | Mean TUNE | HOLD change | HOLD wins | TUNE wins |','|---|---:|---:|---:|---:|---:|---:|']
 for v,s in summaries['32'].items():lines.append(f'| {v} | {s["mean_HOLD"]:.9f} | {s["worst_HOLD"]:.9f} | {s["mean_TUNE"]:.9f} | {s["mean_HOLD_change"]:+.9f} | {s["HOLD_wins"]}/4 | {s["TUNE_wins"]}/4 |')
 lines+=['','The trust gate loses mean HOLD and TUNE, winning only1/4 HOLD pairs. It learned nonconstant mixing: at32 the full-memory root alpha averages0.3038 with within-run standard deviation about0.0119, compared with its learned shared base0.3509. Thus the null result is not explained by an inactive gate. Group masking is effectively flat on HOLD (-0.000005193), with2/4 wins, while improving TUNE in all4 pairs (+0.000175189). Neither passes the declared HOLD confirmation gate. Retain the current random-mask recipe and do not add either graph change.','','| Arm | Teacher | Student | HOLD change | TUNE change |','|---|---|---|---:|---:|']
 for v in ['trust_gate','group_mask']:
  for r in summaries['32'][v]['pairs']:lines.append(f'| {v} | {r["teacher_seed"]} | {r["student_seed"]} | {r["HOLD_change"]:+.9f} | {r["TUNE_change"]:+.9f} |')
 lines+=['','## What the interventions changed','','The trust gate adds four parameters to the shared mixing logit, conditioned on visible observed-neighbor coverage, normalized message disagreement, receiver/message mismatch, and edge concentration. Fixed PPI edge weights, topology and observed-node clamping remain intact. Group masking uses connected FIT-induced PPI groups capped at32 members and the exact same total hidden budget. The ordinary full-FIT graph remains the auxiliary reconstruction path; the masked graph is used for retrieval/alignment.','',
 'Preflight 20-mask averages:','', '| Mask | Hidden fraction | PPI-edge both hidden | KNN16 surviving fraction | Fully hidden groups |','|---|---:|---:|---:|---:|']
 for v,s in pre['mask_20_repeat_average'].items():lines.append(f'| {v} | {s["hidden_fraction"]:.6f} | {s["ppi_edge_both_hidden"]:.6f} | {s["knn16_surviving_fraction"]:.6f} | {s["fully_hidden_group_fraction"]:.6f} |')
 lines+=['','## FIT cell diagnostics','',f'Five disjoint random half-bag partitions per teacher, over {cell["perturbations_with_at_least8_cells"]}/{cell["perturbations_total"]} perturbations with at least8 cached cells. There are {cell["selected_cells"]} selected FIT cells. Cell-count quantiles min/p10/median/p90/max: {cell["count_quantiles"]}. This reuses the fixed selected bags, not the entire source-cell pool.','',
 f'Median response-coordinate reliability: {cell["reliability_median"]:.6f}. Coordinates below0.5: {cell["coordinates_below_half_reliability"]}/64. Their share of measured split noise: {cell["noise_mass_in_low_reliability_coordinates"]:.6f}. Reliability-scaling criterion met: {cell["reliability_scaling_signal"]}.','',
 '| Teacher | Mean split-key cosine | Median split-key distance | Median distance / nearest-other distance | FIT LOO correlation drop | Donor KL |','|---|---:|---:|---:|---:|---:|']
 for seed in sorted({r['teacher_seed'] for r in cell['teacher']}):
  rr=[r for r in cell['teacher'] if r['teacher_seed']==seed];fields=['split_cosine_mean','split_cosine_distance_median','distance_over_nearest_other_median','corr_drop','donor_kl_full_to_half'];lines.append(f'| {seed} | '+' | '.join(f'{mean(rr,k):.6f}' for k in fields)+' |')
 lines+=['',f'Teacher-resampling criterion met: {cell["teacher_resampling_signal"]}. {cell["thresholds"]}','',
 'The coordinate reliability diagnostic does not support noise-based rescaling: all64 axes exceed0.5, with median0.8513. Teacher keys are much more sampling-sensitive: average half-bag cosine is about0.68 and median split-key displacement is comparable to the nearest-other-perturbation distance. FIT LOO correlation drops about0.02. This meets the declared resampling threshold and motivates the separate same-size teacher cell bootstrap follow-up, documented in direct_mil_teacher_bag_bootstrap_protocol_2026-09-28.md. No new consistency loss is imposed.','',
 'These are FIT-local diagnostics. The student and teacher have seen FIT; fixed preprocessing and shared control-estimation errors remain. Split-half reliability does not establish OOS reliability. Smaller half-bags stress sampling variance and cannot by themselves prove that full192 bags are inadequate.','',
 '## Per-epoch losses and verification','','Raw/weighted alignment, reconstruction MSE, ridge penalty, retrieval losses, gradient norms/cosines, masking behavior, and gate distributions are saved every epoch. Teacher component losses are also saved every epoch. Full-FIT reference losses and masked-minibatch losses refer to different information regimes.','',
 f'All {verify["model_count"]} checkpoints replayed with maximum error {verify["max_error"]}. Neutral gate prediction error: {pre["gate_neutral_initial_prediction_error"]}; hidden-seed poison errors: {pre["gate_hidden_response_poison_errors"]}. Reference reproduction is recorded in anchor_verification.json.','',
 f'Executed source: `{gh["headSha"]}`. [Run]({gh["url"]}). Cloud revision: `{cloud["snapshot"]["revision"]}`; {cloud["files"]} files individually verified.','',
 '- [Checkpoint receipts](graph_trust_groups_20260928/receipt.json), [decision and paired metrics](graph_trust_groups_20260928/decision.json).',
 '- [Student loss CSV](graph_trust_groups_20260928/student_loss_trajectories.csv), [teacher loss CSV](graph_trust_groups_20260928/teacher_loss_trajectories.csv), [loss figure](graph_trust_groups_20260928/loss_trajectories.png).',
 '- [Gate and mask figure](graph_trust_groups_20260928/gate_and_mask_diagnostics.png), [cell figure](graph_trust_groups_20260928/cell_diagnostics.png), [raw cell diagnostics](graph_trust_groups_20260928/cell_diagnostics.json).',
 '- [Protocol](direct_mil_graph_trust_groups_protocol_2026-09-28.md), [pre-execution review](direct_mil_graph_trust_groups_review_2026-09-28.md).','',
 'HOLD is adaptive development data. The fixed32 endpoint determines this screen;16 is secondary. The third-teacher gate requires mean HOLD gain>=0.0002, >=3/4 wins and worst HOLD decline<=0.0001. The current adopted recipe remains unchanged unless a subsequent decision is explicitly recorded.']
 (ROOT/'reports/GRAPH_TRUST_AND_GROUPS_2026-09-28.md').write_text('\n'.join(lines).rstrip()+'\n')
 print('PRIMARY',json.dumps(summaries['32']));print('CELL_FOLLOWUP',cell['teacher_resampling_signal'],cell['reliability_scaling_signal'])
 print('GATE_AT32',json.dumps(next(r for r in means if r['variant']=='trust_gate' and r['epoch']==32)))
if __name__=='__main__':main()
