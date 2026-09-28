from pathlib import Path
import hashlib
import json
import statistics
import subprocess

repo = Path(__file__).resolve().parents[2]
read = lambda p: json.loads(p.read_text())
write = lambda p, x: p.write_text(json.dumps(x, indent=2)+'\n')
panels = {}
for name in ('anchor_continue', 'anchor_fade'):
    dest = repo/'reports'/(name+'_20260928')
    r = read(dest/'results.json')
    m = read(dest/'model_manifest.json')
    g = read(dest/'github_run.json')
    v = read(dest/'runner_verification.json')
    c = read(dest/'cloud_results.ref.json')
    assert g['conclusion']=='success' and v['verified'] and v['max_error']==0
    assert c['all_cloud_files_verified'] and v['no_old_predictor_supervision']
    assert v['teacher_frozen_verified']
    checkpoints = {x['config']:x for x in m['checkpoints']}
    endpoint_epochs = (16, 24, 32) if name=='anchor_continue' else (16, 32)
    endpoints = []
    for row in r['rows']:
        if row['student_epoch'] not in endpoint_epochs:
            continue
        rec = checkpoints[row['config']]
        keys = f"teachers/{row['mode']}/{row['teacher_seed']}/keys.npy"
        endpoints.append(dict(metrics=row, checkpoint=rec,
            cloud_checkpoint=c['prefix']+rec['path'], teacher_key_path=c['prefix']+keys,
            teacher_key_sha256=m['files_sha256'][keys]))
    receipt = dict(status='Verified research experiment; frozen go-forward unchanged',
        github_run=g['url'], executed_source=g['headSha'], cloud=c,
        factory=f'rico.experiments.direct_mil_{name}.make_model',
        factory_arguments='device, mode, teacher_seed, student_seed',
        loading='Read checkpoint config, construct factory, load state_dict, eval(); use pinned inputs and teacher keys',
        initialization=('Resume response-supervised student16 checkpoints and AdamW state; original teacher/student/metric were fresh' if name=='anchor_continue' else 'Fresh teacher, student/GNN, metric for every matched trajectory'),
        historical_predictor_supervision=False, ensembles=False, joint_updates=0,
        primary_endpoint=r['primary']['student_epoch'], secondary_endpoint=r['secondary']['student_epoch'],
        HOLD_used_for_checkpoint_selection=False, HOLD_previously_used_for_development=True,
        checkpoints_replayed=v['model_count'], replay_max_error=v['max_error'],
        input_provenance='input_manifest.json, input_reuse.json and model_manifest.json',
        endpoints=endpoints)
    write(dest/'receipt.json', receipt)
    panels[name] = dict(dest=dest, result=r, manifest=m, run=g, verification=v, cloud=c, receipt=receipt)

cont = panels['anchor_continue']['result']['rows']
fade = panels['anchor_fade']['result']['rows']


def summarize(rows, mode, epoch):
    rr = [r for r in rows if r['mode']==mode and r['student_epoch']==epoch]
    return dict(n=len(rr), mean_HOLD=statistics.mean(r['hold_PD'] for r in rr),
        min_HOLD=min(r['hold_PD'] for r in rr), max_HOLD=max(r['hold_PD'] for r in rr),
        mean_TUNE=statistics.mean(r['tune_PD'] for r in rr),
        teacher_ranges={str(s):max(r['hold_PD'] for r in rr if r['student_seed']==s)-min(r['hold_PD'] for r in rr if r['student_seed']==s) for s in (123460,123461)})


curves = {name:{mode:{str(e):summarize(p['result']['rows'],mode,e)
                    for e in sorted({r['student_epoch'] for r in p['result']['rows']})}
               for mode in sorted({r['mode'] for r in p['result']['rows']})}
          for name,p in panels.items()}
# Independent from-scratch reconstruction must match the resumed trajectory.
reproduction=[]
for row in fade:
    if row['mode']!='coordinate1' or row['student_epoch'] not in (16,24,32):
        continue
    other=next(r for r in cont if all(r[k]==row[k] for k in ('mode','teacher_seed','student_seed','student_epoch')))
    error=max(abs(row[k]-other[k]) for k in ('hold_PD','tune_PD','fit_loss','temperature'))
    assert error<1e-7,(row['config'],error)
    reproduction.append(dict(config=row['config'],max_error=error))
teachers={}
for mode in ('coordinate1','fade10'):
    rr=[read(p)['history'][-1] for p in sorted((panels['anchor_fade']['dest']/'teachers'/mode).glob('*/training.json'))]
    teachers[mode]={k:statistics.mean(r[k] for r in rr) for k in ('fit_loo_coefficient_corr','direct_standardized_coefficient_mse','direct_gene_mse')}
    teachers[mode]['final_anchor_weight']=rr[0]['anchor_weight']
summary=dict(curves=curves,teacher_diagnostics=teachers,
    constant_anchor_fresh_vs_resumed=dict(max_error=max(x['max_error'] for x in reproduction),rows=reproduction),
    checkpoint_selection='All fixed endpoints reported; no endpoint promoted based on max HOLD',
    startup_failures=[dict(run='36397130387',reason='Compared new protocol metadata to old input manifest; stopped before training'),
                      dict(run='36397204154',reason='Input verification loop shadowed parent experiment name; stopped before training')])
report=repo/'reports/ANCHOR_CONTINUATION_AND_FADE_2026-09-28.md'
summary_path=repo/'reports/anchor_fade_20260928/followup_comparison.json'
write(summary_path,summary)
lines=['# Frozen-teacher continuation and fading response anchor', '',
       '**Result:** longer student training and a fading teacher anchor each produced a modest improvement. The best fixed fading-anchor endpoint is HOLD0.5791906668478631, still0.0008093331521369 below0.58. The frozen go-forward and best unanchored fresh-response receipt are unchanged.', '',
       'The constant-anchor continuation increased six-run mean HOLD from0.578143 to0.578418 and worst-case HOLD from0.577529 to0.578084. Mean TUNE decreased from0.349150 to0.349029. Mean HOLD was approximately flat between epochs28 and32; this does not support assuming that indefinite continuation will close the remaining gap.', '',
       'On the matched four-run fading comparison at student32, mean HOLD increased from0.578525 to0.578697 and best HOLD from0.579132 to0.579191. Mean TUNE decreased slightly from0.349018 to0.348985. Three of four matched HOLD pairings improved. Fading is a modestly better compromise in this screen, not a demonstrated seed-robust route to0.58.', '',
       'Fading restored teacher FIT retrieval correlation from0.721537 to0.736194 and reduced direct standardized coefficient MSE from0.683325 to0.668462. It retained substantial coordinate agreement, but teacher-seed HOLD gaps at student32 increased from0.000247/0.000579 to0.000743/0.000869 for the two fixed student initializations. The original unanchored teacher gaps were materially larger in the earlier diagnostic. The fading schedule partially recovers teacher fit while retaining much of the observed stability benefit; it does not dominate every metric.', '',
       'Two separate questions were tested: whether the anchored student needed more optimization, and whether releasing teacher coordinate pressure later in training recovers response fit and downstream performance. All endpoints below are individual single-model scores; means summarize runs and are not ensembles.', '',
       '## Student continuation', '',
       'All six fixed-anchor runs and six matched controls resumed at student epoch16 with exact checkpoint, AdamW-moment and shuffle-state restoration. Teacher epoch15 and keys were frozen. Student/metric learning rates were0.0001/0.00001 through epoch32. Primary endpoint32; secondary24; checkpoints16/20/24/28/32.', '',
       '| Teacher | Student epoch | Runs | Mean HOLD | Worst HOLD | Best HOLD | Mean TUNE |', '|---|---:|---:|---:|---:|---:|---:|']
for mode in ('control','coordinate1'):
    for e in (16,20,24,28,32):
        x=curves['anchor_continue'][mode][str(e)]
        lines.append(f"| {mode} | {e} | {x['n']} | {x['mean_HOLD']:.12f} | {x['min_HOLD']:.12f} | {x['max_HOLD']:.12f} | {x['mean_TUNE']:.12f} |")
lines+=['', '## Fading anchor with matched fresh training', '',
        'Teacher seeds123460/123461 crossed with student seeds123460/123461. The constant arm keeps weight1 for15 epochs. The fading arm keeps weight1 for epochs1–5, then linearly reduces it to0.1 at epoch15. Both arms use fresh teachers, students/GNNs and metrics; teacher budget and all other losses are identical. Student rates are0.001 for1–8,0.0003 for9–16 and0.0001 for17–32, with metric rate one tenth.', '',
        'Primary student16 isolates the teacher schedule. Secondary student32 compares the schedules after the same continuation budget. This panel has four runs per arm; the continuation panel has six. Compare within each panel.', '',
        '| Anchor schedule | Student epoch | Runs | Mean HOLD | Worst HOLD | Best HOLD | Mean TUNE |', '|---|---:|---:|---:|---:|---:|---:|']
for mode in ('coordinate1','fade10'):
    for e in (16,32):
        x=curves['anchor_fade'][mode][str(e)]
        lines.append(f"| {mode} | {e} | {x['n']} | {x['mean_HOLD']:.12f} | {x['min_HOLD']:.12f} | {x['max_HOLD']:.12f} | {x['mean_TUNE']:.12f} |")
lines+=['', '| Teacher schedule | FIT retrieval correlation | Direct standardized coefficient MSE | Direct gene MSE | Final anchor weight |', '|---|---:|---:|---:|---:|']
for mode,x in teachers.items():
    lines.append(f"| {mode} | {x['fit_loo_coefficient_corr']:.12f} | {x['direct_standardized_coefficient_mse']:.12f} | {x['direct_gene_mse']:.12f} | {x['final_anchor_weight']:.3f} |")
lines+=['', '| Anchor schedule | Student epoch | Teacher range with student123460 fixed | Teacher range with student123461 fixed |', '|---|---:|---:|---:|']
for mode in ('coordinate1','fade10'):
    for e in (16,32):
        x=curves['anchor_fade'][mode][str(e)]['teacher_ranges']
        lines.append(f"| {mode} | {e} | {x['123460']:.12f} | {x['123461']:.12f} |")
lines+=['', '## Verification and interpretation limits', '',
        f"All100 saved checkpoints across both panels replayed in fresh processes with maximum key/prediction/score error0. The freshly trained constant-anchor models reproduce the independently resumed models at student16/24/32 with maximum score/metric error{summary['constant_anchor_fresh_vs_resumed']['max_error']}. Every cloud artifact was individually hash-verified.", '',
        'Both experiments use measured FIT responses, and students align only to their own response-supervised teacher. The continuation loads previously verified fresh-training checkpoints as starting weights; it does not use a rejected historical predictor as an imitation target. Fixed biological descriptors and FIT-derived preprocessing are retained. No ensembles or joint updates.', '',
        'HOLD is adaptive development data and has repeatedly informed architectural choices. No best-epoch checkpoint selection was used within these panels. Two teacher seeds in the fading panel do not establish population robustness. The original frozen go-forward remains unchanged.', '',
        'Two initial continuation launches stopped before any training: run36397130387 compared new protocol metadata against a parent manifest; run36397204154 then exposed a loop-variable shadowing bug in the same validation code. Both were corrected without changing training settings. The successful source and run below are authoritative.', '',
        '| Panel | Executed source | Run | Cloud revision |', '|---|---|---|---|']
for name,p in panels.items():
    lines.append(f"| [{name}]({name}_20260928/receipt.json) | `{p['run']['headSha']}` | [{p['run']['databaseId'] if 'databaseId' in p['run'] else p['run']['url'].split('/')[-1]}]({p['run']['url']}) | `{p['cloud']['snapshot']['revision']}` |")
lines+=['', 'Exact endpoint checkpoint paths, hashes, model factories, teacher-key hashes, input provenance and verification are in the linked receipts. [Machine-readable comparison](anchor_fade_20260928/followup_comparison.json).', '']
# Only formatting changes; preserve all numeric values.
text='\n'.join(lines)
for a,b in [('epoch16','epoch 16'),('epoch15','epoch 15'),('epoch32','epoch 32'),('endpoint32','endpoint 32'),('secondary24','secondary 24'),('checkpoints16','checkpoints 16'),('rates were0','rates were 0'),('seeds123460','seeds 123460'),('weight1','weight 1'),('for15','for 15'),('to0.1','to 0.1'),('are0.001','are 0.001'),('for1–8','for 1–8'),('for9–16','for 9–16'),('for17–32','for 17–32'),('student16','student 16'),('student32','student 32'),('All100','All 100'),('error0','error 0'),('run363','run 363'),('HOLD0.','HOLD 0.'),('still0.','still 0.'),('below0.','below 0.'),('from0.','from 0.'),('to0.','to 0.'),('epochs28','epochs 28'),('and32','and 32')]:
    text=text.replace(a,b)
report.write_text(text)
for name,p in panels.items():
    (p['dest']/'RESULTS.md').write_text(f"# {name}\n\nSee [the verified comparison](../ANCHOR_CONTINUATION_AND_FADE_2026-09-28.md), [exact receipt](receipt.json), and [full results](results.json).\n")
assert read(repo/'configs/direct_mil_go_forward.json')['canonical_HOLD_PearsonDelta']==0.5802341478686899
subprocess.run(['git','diff','--check'],cwd=repo,check=True)
print('CURVES',json.dumps(curves),flush=True)
print('TEACHERS',json.dumps(teachers),flush=True)
print('REPRODUCTION',summary['constant_anchor_fresh_vs_resumed']['max_error'],flush=True)
print('BEST_FIXED_ANCHORED',max((r for r in cont+fade if r['mode']!='control' and r['student_epoch'] in (16,32)),key=lambda r:r['hold_PD']),flush=True)
print('STATUS',subprocess.check_output(['git','status','--short'],cwd=repo,text=True),flush=True)
