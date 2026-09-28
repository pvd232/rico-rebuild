from pathlib import Path
import csv,json,statistics
repo=Path(__file__).resolve().parents[1]
d=repo/'reports/donor_ridge_combined_20260928'
read=lambda p:json.loads(p.read_text())
write=lambda p,v:p.write_text(json.dumps(v,indent=2)+'\n')
r=read(d/'results.json');manifest=read(d/'model_manifest.json');pre=read(d/'preflight.json');verify=read(d/'runner_verification.json');cloud=read(d/'cloud_results.ref.json');gh=read(d/'github_run.json')
assert verify['verified'] and cloud['all_cloud_files_verified'] and all(pre['paired_donor_reference']['matched_teacher_keys_and_inputs'].values())
rows=[x for x in pre['paired_donor_reference']['pairs'] if x['epoch']==32]
mean=lambda key:statistics.mean(x[key] for x in rows)
summary=dict(n=4,mean_HOLD=mean('hold'),mean_TUNE=mean('tune'),donor_only_mean_HOLD=mean('donor_only_hold'),donor_only_mean_TUNE=mean('donor_only_tune'),mean_HOLD_change=mean('hold_delta'),mean_TUNE_change=mean('tune_delta'),hold_wins=sum(x['hold_delta']>0 for x in rows),tune_wins=sum(x['tune_delta']>0 for x in rows),worst_HOLD=min(x['hold'] for x in rows),best_HOLD=max(x['hold'] for x in rows))
endpoints=[]
for row in r['primary']['rows']:
 rec=next(x for x in manifest['checkpoints'] if x['config']==row['config']);key=f'teachers/d128/{row["teacher_seed"]}/keys.npy'
 endpoints.append(dict(**row,checkpoint=cloud['prefix']+rec['path'],checkpoint_sha256=rec['sha256'],teacher_keys=cloud['prefix']+key,teacher_keys_sha256=manifest['files_sha256'][key]))
receipt=dict(schema='rico.direct_mil.fresh_research_recipe.v1',status='Current fresh research recipe, user-requested ridge update with donor withholding',decision_date='2026-09-28',
 architecture='F+C FiLM teacher; response64 cell bags; original spectral-PPI G student; learned shared 192D metric and temperature',
 teacher=dict(epochs=15,anchor_dimensions=128,anchor_weight='1 through epoch5, linear fade to0.1 at15',frozen_during_student_training=True),
 student=dict(epochs=32,secondary_epoch=16,alignment_weight=1.,variant='combined',donor_withholding_fraction=.2,donor_mask_includes_current_queries=True,
   masking='Retrieval logits, observed graph clamps and KNN proxies; exact surviving top16',
   reconstruction=dict(enabled=True,ridge=.01,weight=.1,scope='Full ordinary FIT graph; affine decoder solved exactly per update',standardized_coefficients=210,intercept_unpenalized=True,inference_use=False)),
 inference=dict(active_models=1,donor_memory='complete FIT',graph='original complete graph',auxiliary_decoder=False),
 fresh_initialization=True,historical_predictor_supervision=False,ensembles_permitted=False,HOLD_is_adaptive_development=True,HOLD_used_for_checkpoint_selection=False,
 executed_source=gh['headSha'],github_run=gh['url'],factory='rico.experiments.direct_mil_varpro_episodic.make_model',
 training_entrypoint='rico.experiments.direct_mil_donor_ridge_combined',training_command='python -m rico.experiments.direct_mil_donor_ridge_combined run --out NEW_OUTPUT_DIRECTORY',
 verification_command='python -m rico.experiments.direct_mil_donor_ridge_combined verify --out OUTPUT_DIRECTORY',
 input_manifest='reports/donor_ridge_combined_20260928/input_manifest.json',protocol='reports/donor_ridge_combined_20260928/protocol.json',
 snapshot=cloud['snapshot'],cloud_prefix=cloud['prefix'],checkpoints_replayed=verify['model_count'],replay_max_error=verify['max_error'],cloud_files_verified=cloud['files'],
 metrics=summary,all_primary_checkpoints=endpoints,
 reference_checkpoint=next(e for e in endpoints if e['teacher_seed']==123460 and e['student_seed']==123460),
 reference_checkpoint_rule='Fixed conventional seed123460 for teacher and student; not the maximum over seed scores',
 prior_donor_only_evidence='reports/donor_confirm_20260928/receipt.json',
 ridge_calibration='reports/donor_confirm_20260928/ridge_calibration.json',
 older_frozen_receipt='configs/frozen_direct_mil_fc_spectral_film_single_058_candidate_2026-09-27.json')
write(d/'receipt.json',receipt)
write(repo/'configs/direct_mil_fresh_research_go_forward.json',receipt)

def flat(obj,prefix=''):
 out={}
 for k,v in obj.items():
  if isinstance(v,dict):out.update(flat(v,prefix+k+'.'))
  elif isinstance(v,(int,float,str,bool)) or v is None:out[prefix+k]=v
 return out

def csvwrite(path,rows):
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
logs=[]
for p in sorted((d/'logs').glob('*.json')):
 z=read(p)
 logs.extend(dict(arm=z['arm'],**z['config'],**flat(e)) for e in z['epochs'])
csvwrite(d/'student_loss_trajectories.csv',logs)
teachers=[]
for p in sorted((d/'teachers').glob('*/*/training.json')):teachers.extend(flat(z) for z in read(p)['history'])
csvwrite(d/'teacher_loss_trajectories.csv',teachers)
lines=['# Requested donor withholding and calibrated ridge combination','','The current fresh research recipe now uses donor withholding20% with reconstruction ridge0.01 and auxiliary weight0.1. This is an actual combined training run; the ridge change would be inert with the auxiliary off. Full128 fading anchor and teacher15/student32 endpoints are retained.','',
 '| Variant | Mean HOLD | Mean TUNE |','|---|---:|---:|',f'| Retained donor-only reference | {summary["donor_only_mean_HOLD"]:.9f} | {summary["donor_only_mean_TUNE"]:.9f} |',f'| Donor withholding plus ridge0.01 reconstruction | {summary["mean_HOLD"]:.9f} | {summary["mean_TUNE"]:.9f} |','',
 f'Paired mean HOLD change: {summary["mean_HOLD_change"]:+.9f}; paired mean TUNE change: {summary["mean_TUNE_change"]:+.9f}. HOLD improves in {summary["hold_wins"]}/4 pairs, TUNE in {summary["tune_wins"]}/4. These are two teacher seeds by two student seeds, not an ensemble. The combination has not received a third-teacher confirmation. HOLD remains adaptive development data.','',
 '| Teacher seed | Student seed | Donor-only HOLD | Combined HOLD | HOLD change | TUNE change |','|---|---|---:|---:|---:|---:|']
for x in rows:lines.append(f'| {x["teacher_seed"]} | {x["student_seed"]} | {x["donor_only_hold"]:.9f} | {x["hold"]:.9f} | {x["hold_delta"]:+.9f} | {x["tune_delta"]:+.9f} |')
lines += ['','All teacher/student/metric states were freshly initialized. Newly trained teacher-key hashes and fixed input tensor hashes match the donor-only reference exactly. Historical model metrics are read only after training for comparison; historical models provide no supervision. The auxiliary uses the ordinary full FIT graph, while the retrieval/alignment branch uses masked donors and graph inputs. At deployment the model uses complete FIT memory and the original graph; the auxiliary decoder is absent.','',
 '## Loss magnitudes','','| Epoch | Alignment | Reconstruction MSE | Weighted reconstruction MSE | Weighted ridge | Alignment gradient | Reconstruction gradient |','|---|---:|---:|---:|---:|---:|---:|']
fields=['full_fit.alignment_raw','full_fit.reconstruction_raw','full_fit.reconstruction_weighted','full_fit.decoder_ridge_weighted','gradient_probe.weighted_norms.alignment','gradient_probe.weighted_norms.reconstruction']
for epoch in [0,16,32]:
 rr=[x for x in logs if x['epoch']==epoch];lines.append(f'| {epoch} | '+' | '.join(f'{statistics.mean(x[k] for x in rr):.9f}' for k in fields)+' |')
lines+=['','Gradient probes use fixed128 queries; actual auxiliary updates use full FIT. The actual auxiliary objective includes both weighted MSE and weighted ridge. Teacher losses are also logged every epoch.','',
 '## Receipt','',f'- [Successful run]({gh["url"]}); executed source `{gh["headSha"]}`.',f'- Cloud revision `{cloud["snapshot"]["revision"]}`.',f'- {verify["model_count"]} checkpoints replayed; maximum error {verify["max_error"]}; {cloud["files"]} cloud files verified.',
 '- [Current fresh research configuration](../configs/direct_mil_fresh_research_go_forward.json). Its representative checkpoint uses the fixed conventional teacher/student seed123460. It also lists every endpoint and exact checkpoint/key hashes.',
 '- [Detailed receipt](donor_ridge_combined_20260928/receipt.json), [student losses](donor_ridge_combined_20260928/student_loss_trajectories.csv), [teacher losses](donor_ridge_combined_20260928/teacher_loss_trajectories.csv).',
 '- The older frozen checkpoint receipt remains an immutable historical artifact. The current fresh research configuration above is the recipe for this experiment stream.',
 '- [Ranked next experiments](DIRECT_MIL_NEXT_STACK_EXPERIMENTS_2026-09-28.md).']
(repo/'reports/DONOR_RIDGE_COMBINATION_2026-09-28.md').write_text('\n'.join(lines).rstrip()+'\n')
print('SUMMARY',json.dumps(summary));print('REFERENCE',receipt['reference_checkpoint']['hold_PD'],receipt['reference_checkpoint']['checkpoint_sha256'])
