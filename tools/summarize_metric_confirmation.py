"""Pool matched screen/third-teacher evidence and pin a reviewable candidate."""
from pathlib import Path
import json,statistics
from summarize_metric_tuning import flatten,csv_write
ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text())
write=lambda p,v:p.write_text(json.dumps(v,indent=2)+'\n')
mean=statistics.mean


def main():
    screen=ROOT/'reports/metric_tuning_20260928';d=ROOT/'reports/metric_rate_confirm_20260928'
    a=read(screen/'results.json');b=read(d/'results.json');cloud=read(d/'cloud_results.ref.json');manifest=read(d/'model_manifest.json')
    verify=read(d/'runner_verification.json');gh=read(d/'github_run.json');audit=read(d/'anchor_verification.json')
    assert verify['verified'] and verify['metric_diagnostics_verified'] and cloud['all_cloud_files_verified'] and audit['third_teacher_key_hash_matches_prior']
    panels={}
    for epoch in (16,32):
        for name,result in [('screen',a),('confirmation',b),('pooled',dict(rows=a['rows']+b['rows']))]:
            rows=[r for r in result['rows'] if r['student_epoch']==epoch and r['variant'] in ('reference','matrix_lr003')]
            ref={(r['teacher_seed'],r['student_seed']):r for r in rows if r['variant']=='reference'}
            rr=[r for r in rows if r['variant']=='matrix_lr003'];pairs=[]
            for r in rr:
                old=ref[r['teacher_seed'],r['student_seed']]
                pairs.append(dict(teacher_seed=r['teacher_seed'],student_seed=r['student_seed'],reference_HOLD=old['hold_PD'],HOLD=r['hold_PD'],
                    reference_TUNE=old['tune_PD'],TUNE=r['tune_PD'],HOLD_change=r['hold_PD']-old['hold_PD'],TUNE_change=r['tune_PD']-old['tune_PD']))
            panels[f'{name}_{epoch}']=dict(n=len(pairs),reference_mean_HOLD=mean(r['reference_HOLD'] for r in pairs),mean_HOLD=mean(r['HOLD'] for r in pairs),
                reference_mean_TUNE=mean(r['reference_TUNE'] for r in pairs),mean_TUNE=mean(r['TUNE'] for r in pairs),
                mean_HOLD_change=mean(r['HOLD_change'] for r in pairs),mean_TUNE_change=mean(r['TUNE_change'] for r in pairs),
                HOLD_wins=sum(r['HOLD_change']>0 for r in pairs),TUNE_wins=sum(r['TUNE_change']>0 for r in pairs),
                worst_HOLD=min(r['HOLD'] for r in pairs),reference_worst_HOLD=min(r['reference_HOLD'] for r in pairs),pairs=pairs)
    passed=panels['confirmation_32']['HOLD_wins']==2
    endpoints=[]
    for row in b['primary']['rows']:
        rec=next(r for r in manifest['checkpoints'] if r['config']==row['config']);keys=f'teachers/d128/{row["teacher_seed"]}/keys.npy'
        endpoints.append(dict(**row,checkpoint=cloud['prefix']+rec['path'],checkpoint_sha256=rec['sha256'],
            teacher_keys=cloud['prefix']+keys,teacher_keys_sha256=manifest['files_sha256'][keys]))
    receipt=dict(status='Third-teacher confirmation complete',source_commit=gh['headSha'],github_run=gh['url'],
        factory='rico.experiments.direct_mil_metric_tuning.make_model',training_entrypoint='rico.experiments.direct_mil_metric_rate_confirm',
        snapshot=cloud['snapshot'],prefix=cloud['prefix'],teacher_epoch=15,primary_epoch=32,
        primary_checkpoints=endpoints,checkpoints_replayed=verify['model_count'],max_replay_error=verify['max_error'],
        metric_diagnostic_max_error=verify['metric_diagnostic_max_error'],cloud_files_verified=cloud['files'],confirmation_passed=passed,
        no_old_predictor_supervision=True,ensembles=False)
    write(d/'receipt.json',receipt);write(d/'decision.json',dict(panels=panels,confirmation_passed=passed,recipe_pointer_changed=False))
    logs=[];teachers=[]
    for f in sorted((d/'logs').glob('*.json')):
        x=read(f);logs.extend(dict(arm=x['arm'],**x['config'],**flatten(e)) for e in x['epochs'])
    for f in sorted((d/'teachers').glob('*/*/training.json')):teachers.extend(flatten(e) for e in read(f)['history'])
    csv_write(d/'student_loss_and_metric_trajectories.csv',logs);csv_write(d/'teacher_loss_trajectories.csv',teachers)
    csv_write(d/'pooled_epoch32_pairs.csv',panels['pooled_32']['pairs'])
    old_receipt=read(screen/'receipt.json');allpoints=[]
    for source in [old_receipt,receipt]:
        for row in source['primary_checkpoints']:
            if row['variant']=='matrix_lr003':allpoints.append(dict(**row,snapshot=source['snapshot'],source_commit=source['source_commit'],github_run=source['github_run']))
    fixed=next(r for r in allpoints if r['teacher_seed']==123460 and r['student_seed']==123460)
    recipe=read(ROOT/'configs/direct_mil_fresh_research_go_forward.json')
    candidate=dict(schema='rico.direct_mil.metric_rate_candidate.v1',status='Verified research candidate; current go-forward pointer unchanged',
        date='2026-09-28',architecture=recipe['architecture'],teacher=recipe['teacher'],student=recipe['student'],inference=recipe['inference'],
        metric=dict(shared_matrix=[192,192],initialization='Identity',gram_regularization=.1,matrix_lr_ratio=.03,temperature_lr_ratio=.1,
            temperature_initial=.115,temperature_learned=True,student_lr_schedule='1e-3 epochs1-8;3e-4 epochs9-16;1e-4 epochs17-32'),
        teacher_cell_sampling='Original fixed selected bags; no bootstrap',fresh_training=True,historical_predictor_supervision=False,ensembles=False,
        factory='rico.experiments.direct_mil_metric_tuning.make_model',variant='matrix_lr003',
        reference_checkpoint_rule='Conventional fixed teacher123460/student123460, never maximum-over-seeds',reference_checkpoint=fixed,
        all_primary_checkpoints=allpoints,screen=panels['screen_32'],confirmation=panels['confirmation_32'],pooled=panels['pooled_32'],
        confirmation_passed=passed,receipts=['reports/metric_tuning_20260928/receipt.json','reports/metric_rate_confirm_20260928/receipt.json'],
        HOLD_is_adaptive_development=True,HOLD_used_for_epoch_selection=False)
    if passed:write(ROOT/'configs/direct_mil_metric_rate_candidate_2026-09-28.json',candidate)
    lines=['# Slower learned metric: third-teacher confirmation','',
        'Compare matrix LR0.03 versus0.1 times the student LR. Temperature retains its original learned rate0.1; Gram penalty stays0.1. Fixed cell bags, full fading anchor, donor withholding20%, reconstruction ridge0.01/weight0.1, teacher15 and student32 remain identical.','',
        '| Panel | Seed pairs | Reference HOLD | Slower matrix HOLD | HOLD change | Reference TUNE | Slower matrix TUNE | HOLD wins | TUNE wins |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['screen','confirmation','pooled']:
        s=panels[name+'_32'];lines.append(f'| {name} | {s["n"]} | {s["reference_mean_HOLD"]:.9f} | {s["mean_HOLD"]:.9f} | {s["mean_HOLD_change"]:+.9f} | {s["reference_mean_TUNE"]:.9f} | {s["mean_TUNE"]:.9f} | {s["HOLD_wins"]}/{s["n"]} | {s["TUNE_wins"]}/{s["n"]} |')
    lines+=['',f'Confirmation passed: {passed}. The pooled result includes three teachers crossed with two students; it must not be compared directly with a four-pair baseline. No best seed or best epoch was selected.','',
        '| Teacher | Student | Reference HOLD | Slower matrix HOLD | HOLD change | TUNE change |','|---|---|---:|---:|---:|---:|']
    for r in panels['pooled_32']['pairs']:lines.append(f'| {r["teacher_seed"]} | {r["student_seed"]} | {r["reference_HOLD"]:.9f} | {r["HOLD"]:.9f} | {r["HOLD_change"]:+.9f} | {r["TUNE_change"]:+.9f} |')
    lines+=['','## Receipt and interpretation','',
        'The first screen found weaker geometry penalties and faster matrix learning consistently worse. A slower matrix rate gives the largest screened mean gain. This is consistent with reducing metric overfitting or limiting joint student/metric movement, but does not distinguish those mechanisms or establish that longer training at the slower rate would preserve the gain.',
        'Temperature freezing/slowing gave much smaller gains. The response-coordinate anchor and raw128 student alignment remain unchanged. This is one fresh predictor per checkpoint, with no previous-model imitation or prediction averaging. Cell bootstrap remains excluded: its measured half-bag consistency gain came with a consistent HOLD cost.','',
        f'Confirmation source `{gh["headSha"]}`. [Run]({gh["url"]}). Cloud revision `{cloud["snapshot"]["revision"]}`. All20 confirmation checkpoints replayed; maximum error {verify["max_error"]}. All {cloud["files"]} cloud files individually verified. The freshly trained third-teacher key hash matches the prior receipt.','',
        '- [Confirmation receipt](metric_rate_confirm_20260928/receipt.json), [paired decisions](metric_rate_confirm_20260928/decision.json), [full nine-setting screen](METRIC_TUNING_2026-09-28.md).',
        '- [Candidate receipt](../configs/direct_mil_metric_rate_candidate_2026-09-28.json), [protocol and review](direct_mil_metric_rate_confirm_protocol_2026-09-28.md).',
        '- [Student/metric traces](metric_rate_confirm_20260928/student_loss_and_metric_trajectories.csv), [teacher loss traces](metric_rate_confirm_20260928/teacher_loss_trajectories.csv), [all six pairs](metric_rate_confirm_20260928/pooled_epoch32_pairs.csv).','',
        'The candidate receipt is separate from the existing go-forward pointer. HOLD remains adaptive development data; repeated seeds are a stability check, not an independent test population.']
    (ROOT/'reports/METRIC_RATE_CONFIRMATION_2026-09-28.md').write_text('\n'.join(lines).rstrip()+'\n')
    print(json.dumps(dict(panels=panels,confirmation_passed=passed),indent=2))

if __name__=='__main__':main()
