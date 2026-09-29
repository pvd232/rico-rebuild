"""Summarize the fixed-endpoint GenePT placement experiment and its receipts."""
from pathlib import Path
import argparse,csv,json,statistics

ROOT=Path(__file__).resolve().parents[1]
mean=statistics.mean
read=lambda p:json.loads(p.read_text())
LABELS=dict(reference='Original graph GenePT',no_text='No GenePT',concat='Student concatenation',film='Student FiLM',scorer='Shared metric text map')

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def flatten(value,prefix=''):
    result={}
    for key,v in value.items():
        name=prefix+key
        if isinstance(v,dict):result.update(flatten(v,name+'.'))
        else:result[name]=v
    return result

def csv_write(path,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,lineterminator='\n');w.writeheader();w.writerows(rows)

def archive(folder):
    d=ROOT/'reports'/folder
    result=read(d/'results.json');p=read(d/'protocol.json');v=read(d/'runner_verification.json')
    cloud=read(d/'cloud_results.ref.json');gh=read(d/'github_run.json');m=read(d/'model_manifest.json')
    assert gh['conclusion']=='success' and v['verified'] and v['max_error']<1e-6 and cloud['all_cloud_files_verified']
    assert v['model_count']==p['expected_saved_checkpoints'] and v['teacher_frozen_verified'] and v['loss_logs_verified']
    assert read(d/'anchor_verification.json')['verified'] and read(d/'preflight.json')['locked_baseline_one_step_exact']
    logs=[];teachers=[]
    for path in sorted((d/'logs').glob('*.json')):
        x=read(path);logs.extend(dict(arm=x['arm'],**x['config'],**flatten(e)) for e in x['epochs'])
    for path in sorted((d/'teachers').glob('*/*/training.json')):
        teachers.extend(dict(teacher_seed=int(path.parent.name),**flatten(e)) for e in read(path)['history'])
    assert len(logs)==len(p['arms'])*33
    csv_write(d/'student_loss_and_gradient_trajectories.csv',logs)
    csv_write(d/'teacher_loss_trajectories.csv',teachers)
    csv_write(d/'all_endpoints.csv',[flatten(row) for row in result['rows']])
    checkpoints=[]
    for row in result['rows']:
        rec=next(r for r in m['checkpoints'] if r['config']==row['config'])
        keys=f'teachers/d128/{row["teacher_seed"]}/keys.npy'
        checkpoints.append(dict(**row,checkpoint=cloud['prefix']+rec['path'],checkpoint_sha256=rec['sha256'],
            teacher_keys=cloud['prefix']+keys,teacher_keys_sha256=m['files_sha256'][keys],
            source_commit=gh['headSha'],github_run=gh['url'],snapshot=cloud['snapshot']))
    receipt=dict(status='Verified GenePT replacement experiment; frozen recipe unchanged',source_commit=gh['headSha'],github_run=gh['url'],
        factory='rico.experiments.direct_mil_genept_replacement.make_model',training_entrypoint='rico.experiments.direct_mil_genept_replacement',
        snapshot=cloud['snapshot'],prefix=cloud['prefix'],variants=p['variants'],teacher_seeds=p['teacher_seeds'],
        teacher_epoch=15,student_epochs=p['save_epochs'],primary_endpoint=32,checkpoints=checkpoints,
        checkpoints_replayed=v['model_count'],max_replay_error=v['max_error'],cloud_files_verified=cloud['files'],
        old_predictor_supervision=False,ensembles=False)
    write(d/'receipt.json',receipt)
    return result,p,receipt,logs

def compare(rows,variants,epoch=32):
    chosen=[r for r in rows if r['student_epoch']==epoch]
    index={(r['variant'],r['teacher_seed'],r['student_seed']):r for r in chosen}
    summary={};pairs=[]
    for variant in variants:
        rr=[r for r in chosen if r['variant']==variant];assert rr
        ref=[index['reference',r['teacher_seed'],r['student_seed']] for r in rr]
        nt=[index['no_text',r['teacher_seed'],r['student_seed']] for r in rr]
        delta=[r['hold_PD']-b['hold_PD'] for r,b in zip(rr,ref)]
        dnt=[r['hold_PD']-b['hold_PD'] for r,b in zip(rr,nt)]
        summary[variant]=dict(n=len(rr),mean_HOLD=mean(r['hold_PD'] for r in rr),mean_TUNE=mean(r['tune_PD'] for r in rr),
            mean_HOLD_change=mean(delta),mean_TUNE_change=mean(r['tune_PD']-b['tune_PD'] for r,b in zip(rr,ref)),
            HOLD_wins=sum(d>0 for d in delta),mean_HOLD_change_vs_no_text=mean(dnt),HOLD_wins_vs_no_text=sum(d>0 for d in dnt),
            worst_HOLD=min(r['hold_PD'] for r in rr),worst_HOLD_change=min(r['hold_PD'] for r in rr)-min(r['hold_PD'] for r in ref))
        pairs.extend(dict(variant=variant,teacher_seed=r['teacher_seed'],student_seed=r['student_seed'],HOLD=r['hold_PD'],
            TUNE=r['tune_PD'],HOLD_change=dr,HOLD_change_vs_no_text=dn) for r,dr,dn in zip(rr,delta,dnt))
    return summary,pairs

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--folder',default='genept_replacement_20260928');a=parser.parse_args()
    d=ROOT/'reports'/a.folder;result,p,receipt,logs=archive(a.folder)
    summary,pairs=compare(result['rows'],p['variants']);secondary,_=compare(result['rows'],p['variants'],16)
    screen=p['teacher_seeds']==[123460,123461]
    for variant,s in summary.items():
        s['screen_confirmation_gate']=bool(screen and variant!='reference' and s['n']==4 and s['mean_HOLD_change']>=.0002 and s['HOLD_wins']>=3 and s['worst_HOLD_change']>=-.0001)
    decision=dict(primary_endpoint=32,secondary_endpoint=16,summary=summary,secondary=secondary,
        qualifying_variants=[v for v in p['variants'] if summary[v]['screen_confirmation_gate']],
        automatic_promotion=False,frozen_recipe_changed=False)
    write(d/'decision.json',decision);csv_write(d/'paired_primary_endpoints.csv',pairs)
    lines=['# GenePT replacement at a fixed student endpoint','',
        'Fresh measured-FIT teacher/student training; teacher15 frozen for student training; student32 is the primary endpoint. Every alternative removes the original graph GenePT module. The no-text control measures whether the original path itself contributes. All common parameters and initial predictions are matched.','',
        '| Sole text path | Mean HOLD | Change vs original | Change vs no text | Mean TUNE | HOLD wins vs original | Worst HOLD |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for variant,s in summary.items():
        lines.append(f'| {LABELS[variant]} | {s["mean_HOLD"]:.9f} | {s["mean_HOLD_change"]:+.9f} | {s["mean_HOLD_change_vs_no_text"]:+.9f} | {s["mean_TUNE"]:.9f} | {s["HOLD_wins"]}/{s["n"]} | {s["worst_HOLD"]:.9f} |')
    lines+=['','| Text path | Teacher | Student | HOLD | Change vs original | Change vs no text | TUNE |','|---|---:|---:|---:|---:|---:|---:|']
    for r in pairs:lines.append(f'| {r["variant"]} | {r["teacher_seed"]} | {r["student_seed"]} | {r["HOLD"]:.9f} | {r["HOLD_change"]:+.9f} | {r["HOLD_change_vs_no_text"]:+.9f} | {r["TUNE"]:.9f} |')
    lines+=['','## Interpretation','',
        f'Removing the original GenePT path changes mean HOLD by {summary["no_text"]["mean_HOLD_change"]:+.9f} and wins {summary["no_text"]["HOLD_wins"]}/{summary["no_text"]["n"]} matched pairs.']
    for variant in p['variants']:
        if variant in ('reference','no_text'):continue
        s=summary[variant]
        lines+=['',f'{LABELS[variant]} improves on the no-text control in {s["HOLD_wins_vs_no_text"]}/{s["n"]} pairs (mean {s["mean_HOLD_change_vs_no_text"]:+.9f}); versus the original graph path it wins {s["HOLD_wins"]}/{s["n"]} (mean {s["mean_HOLD_change"]:+.9f}).']
    if 'film' in p['variants']:
        for seed in (123460,123461):
            rr=[r for r in pairs if r['variant']=='film' and r['student_seed']==seed]
            lines+=['',f'FiLM student seed {seed}: HOLD changes versus the original across the two teachers are '+', '.join(f'{r["HOLD_change"]:+.9f}' for r in rr)+'.']
    lines+=['','No replacement passed the predeclared confirmation gate. Retain the frozen original graph GenePT recipe.' if not decision['qualifying_variants'] else 'Run fixed-endpoint third-teacher confirmation for the qualifying variants before considering any recipe change.',
        '', '## Learning diagnostics','',
        'Full-FIT losses at initialization and epoch32, averaged over matched trajectories. Alignment is cosine loss at weight1; reconstruction is weighted by0.1. Gradient norms are computed separately for each objective on a fixed masked FIT128 probe; they are not parameter-update magnitudes.','',
        '| Path | Epoch | Alignment | Weighted reconstruction | Text norm | Text response gradient | Text alignment gradient | Text reconstruction gradient |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for variant in p['variants']:
        for epoch in (0,32):
            rr=[r for r in logs if r['variant']==variant and r['epoch']==epoch]
            keys=['full_fit.alignment_raw','full_fit.reconstruction_weighted','text_and_metric.text_parameter_norm',
                'text_and_metric.text_gradient_norms.response','text_and_metric.text_gradient_norms.alignment','text_and_metric.text_gradient_norms.reconstruction']
            lines.append(f'| {variant} | {epoch} | '+' | '.join(f'{mean(r[k] for r in rr):.7g}' for k in keys)+' |')
    lines+=['','The scorer text map receives retrieval and its own regularization gradients. Alignment and the analytic reconstruction readout operate on the student query before this map, so their text-map gradients are zero by construction. The teacher receives no student-stage gradients in any arm.','',
        'Epoch16 diagnostic HOLD means: '+', '.join(f'{v}={s["mean_HOLD"]:.9f}' for v,s in secondary.items())+'. No epoch was selected retrospectively.','',
        'Predeclared confirmation gate: four-pair mean HOLD gain >=0.0002, at least3/4 wins, and worst HOLD no more than0.0001 below the reference worst. Qualifying variants: '+(', '.join(decision['qualifying_variants']) or 'none')+'.',
        '',f'Executed source `{receipt["source_commit"]}`. [GitHub run]({receipt["github_run"]}). Cloud revision `{receipt["snapshot"]["revision"]}`. All {receipt["checkpoints_replayed"]} checkpoints replayed in a fresh process; maximum error {receipt["max_replay_error"]}. All {receipt["cloud_files_verified"]} cloud files hash verified.','',
        f'- [Exact model receipts]({a.folder}/receipt.json), [paired endpoints]({a.folder}/paired_primary_endpoints.csv), [all endpoints]({a.folder}/all_endpoints.csv).',
        f'- [Every-epoch loss and gradient traces]({a.folder}/student_loss_and_gradient_trajectories.csv), [teacher traces]({a.folder}/teacher_loss_trajectories.csv), [decision]({a.folder}/decision.json).',
        '- [Protocol](direct_mil_genept_replacement_protocol_2026-09-28.md), [implementation review](direct_mil_genept_replacement_review_2026-09-28.md).','',
        'Placement changes necessarily change parameter count and gradient routes. The text scorer also receives a separate0.1 Frobenius penalty at the metric learning rate. These are matched recipe comparisons, not parameter-count-matched causal tests of placement alone. HOLD is adaptive development data; repeated seeds do not create an independent test population. No ensembles, previous-predictor targets, best-seed selection or frozen-pointer changes.']
    name='GENEPT_REPLACEMENT_2026-09-28.md' if screen else 'GENEPT_REPLACEMENT_CONFIRMATION_2026-09-28.md'
    (ROOT/'reports'/name).write_text('\n'.join(lines)+'\n')
    print(json.dumps(decision))

if __name__=='__main__':main()
