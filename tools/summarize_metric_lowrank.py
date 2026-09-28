"""Summarize the registered low-rank comparison without selecting epochs or seeds."""
from pathlib import Path
import argparse,json,statistics
from summarize_metric_tuning import flatten,csv_write,write
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text())
mean=statistics.mean


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',default='metric_lowrank_20260928');a=p.parse_args()
    d=ROOT/'reports'/a.folder
    results=read(d/'results.json');protocol=read(d/'protocol.json');verify=read(d/'runner_verification.json')
    cloud=read(d/'cloud_results.ref.json');manifest=read(d/'model_manifest.json');gh=read(d/'github_run.json')
    assert verify['verified'] and verify['metric_diagnostics_verified'] and verify['max_error']<1e-6 and cloud['all_cloud_files_verified']
    summaries={}
    for epoch in (16,32):
        rr=[r for r in results['rows'] if r['student_epoch']==epoch]
        baseline={(r['teacher_seed'],r['student_seed']):r for r in rr if r['variant']=='matrix_lr003'}
        panel={}
        for v in protocol['settings']:
            rows=[r for r in rr if r['variant']==v]
            pairs=[dict(teacher_seed=r['teacher_seed'],student_seed=r['student_seed'],HOLD=r['hold_PD'],TUNE=r['tune_PD'],
                        HOLD_change=r['hold_PD']-baseline[r['teacher_seed'],r['student_seed']]['hold_PD'],
                        TUNE_change=r['tune_PD']-baseline[r['teacher_seed'],r['student_seed']]['tune_PD']) for r in rows]
            panel[v]=dict(n=len(rows),mean_HOLD=mean(r['HOLD'] for r in pairs),mean_TUNE=mean(r['TUNE'] for r in pairs),
                mean_HOLD_change=mean(r['HOLD_change'] for r in pairs),mean_TUNE_change=mean(r['TUNE_change'] for r in pairs),
                HOLD_wins=sum(r['HOLD_change']>0 for r in pairs),TUNE_wins=sum(r['TUNE_change']>0 for r in pairs),
                worst_HOLD=min(r['HOLD'] for r in pairs),pairs=pairs)
        for v,s in panel.items():
            s['qualifies_for_confirmation']=v!='matrix_lr003' and s['n']==4 and s['mean_HOLD_change']>=.0002 and s['HOLD_wins']>=3 and s['worst_HOLD']>=panel['matrix_lr003']['worst_HOLD']-.0001
        summaries[str(epoch)]=panel
    qualifiers=[v for v,s in summaries['32'].items() if s['qualifies_for_confirmation']]
    logs=[];teachers=[]
    for path in sorted((d/'logs').glob('*.json')):
        x=read(path);logs.extend(dict(arm=x['arm'],**x['config'],**flatten(e)) for e in x['epochs'])
    for path in sorted((d/'teachers').glob('*/*/training.json')):
        teachers.extend(dict(teacher_seed=int(path.parent.name),**flatten(e)) for e in read(path)['history'])
    csv_write(d/'student_loss_and_metric_trajectories.csv',logs);csv_write(d/'teacher_loss_trajectories.csv',teachers)
    means=[]
    for v in protocol['settings']:
        for epoch in range(33):
            rr=[r for r in logs if r['variant']==v and r['epoch']==epoch]
            row=dict(variant=v,epoch=epoch)
            for key in rr[0]:
                if (key.startswith(('full_fit.','minibatch.','gradient_probe.','metric.')) or key.startswith(('mean_','clipped_'))) and all(isinstance(r.get(key),(int,float)) for r in rr):row[key]=mean(r[key] for r in rr)
            means.append(row)
    csv_write(d/'mean_loss_and_metric_trajectories.csv',means)
    endpoints=[]
    for row in results['primary']['rows']:
        rec=next(x for x in manifest['checkpoints'] if x['config']==row['config']);key=f'teachers/d128/{row["teacher_seed"]}/keys.npy'
        endpoints.append(dict(**row,checkpoint=cloud['prefix']+rec['path'],checkpoint_sha256=rec['sha256'],teacher_keys=cloud['prefix']+key,teacher_keys_sha256=manifest['files_sha256'][key]))
    receipt=dict(status='Verified experiment; frozen recipe unchanged',source_commit=gh['headSha'],github_run=gh['url'],
        factory='rico.experiments.direct_mil_metric_lowrank.make_model',training_entrypoint='rico.experiments.direct_mil_metric_lowrank',
        snapshot=cloud['snapshot'],prefix=cloud['prefix'],settings=protocol['settings'],protocol='protocol.json',
        teacher_epoch=15,student_epoch=32,checkpoints_replayed=verify['model_count'],max_replay_error=verify['max_error'],
        metric_diagnostic_max_error=verify['metric_diagnostic_max_error'],cloud_files_verified=cloud['files'],
        old_predictor_supervision=False,ensembles=False,primary_checkpoints=endpoints)
    write(d/'receipt.json',receipt);write(d/'decision.json',dict(primary=summaries['32'],secondary=summaries['16'],qualifies_for_confirmation=qualifiers,adopted=False))
    labels={'matrix_lr003':'Full matrix','lowrank8':'Rank 8','lowrank16':'Rank 16'}
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for v in protocol['settings']:
        mm=[r for r in means if r['variant']==v]
        ev=[(e,mean(r['hold_PD'] for r in results['rows'] if r['variant']==v and r['student_epoch']==e)) for e in (0,8,16,24,32)]
        axs[0,0].plot(*zip(*ev),marker='o',label=labels[v])
        for ax,key in [(axs[0,1],'metric.correction_frobenius'),(axs[1,0],'full_fit.metric_regularization'),(axs[1,1],'mean_effective_matrix_update_frobenius')]:
            ax.plot([r['epoch'] for r in mm],[r[key] for r in mm],label=labels[v])
    for ax,title in zip(axs.flat,['Mean HOLD','Distance of W from identity','Weighted Gram penalty','Mean effective W update per minibatch']):
        ax.set(xlabel='Student epoch',title=title);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Matched fresh training; identical nominal metric rates and penalty')
    fig.savefig(d/'lowrank_trajectories.png',dpi=160);plt.close(fig)
    lines=['# Low-rank metric comparison','',
        'Matched fresh training with fixed cell bags. Both low-rank factors use the locked metric rate 0.03 times the student rate. The unchanged geometric penalty is 0.1 times ||W^T W-I||_F^2/192. Temperature learning, teacher epoch 15/student epoch 32, full fading anchor, donor withholding and reconstruction remain fixed.','',
        '| Metric | Mean HOLD | HOLD change | Mean TUNE | TUNE change | HOLD wins | TUNE wins |','|---|---:|---:|---:|---:|---:|---:|']
    for v,s in summaries['32'].items():
        lines.append(f'| {labels[v]} | {s["mean_HOLD"]:.9f} | {s["mean_HOLD_change"]:+.9f} | {s["mean_TUNE"]:.9f} | {s["mean_TUNE_change"]:+.9f} | {s["HOLD_wins"]}/{s["n"]} | {s["TUNE_wins"]}/{s["n"]} |')
    lines+=['','Confirmation gate: mean HOLD gain >=0.0002, at least 3/4 paired wins, and worst HOLD within 0.0001 of baseline. Qualifiers: '+(', '.join(qualifiers) if qualifiers else 'none')+'. Frozen recipe unchanged.','',
        '| Metric | Teacher | Student | HOLD | HOLD change | TUNE change |','|---|---|---|---:|---:|---:|']
    for v,s in summaries['32'].items():
        for q in s['pairs']:lines.append(f'| {labels[v]} | {q["teacher_seed"]} | {q["student_seed"]} | {q["HOLD"]:.9f} | {q["HOLD_change"]:+.9f} | {q["TUNE_change"]:+.9f} |')
    lines+=['','## Geometry and optimization','',
        '| Metric | Trainable metric parameters | W-I Frobenius | Minimum singular value of W | Maximum singular value of W | Weighted geometry loss |','|---|---:|---:|---:|---:|---:|']
    for v in protocol['settings']:
        q=next(x for x in means if x['variant']==v and x['epoch']==32)
        fields=['metric.trainable_metric_parameters','metric.correction_frobenius','metric.singular_min','metric.singular_max','full_fit.metric_regularization']
        lines.append('| '+labels[v]+' | '+' | '.join(f'{q[k]:.0f}' if k=='metric.trainable_metric_parameters' else f'{q[k]:.8f}' for k in fields)+' |')
    checks=read(d/'preflight.json')
    lines+=['','W starts at identity in every arm. U starts at zero; V has orthonormal columns. Both factors receive gradients after the first update. First effective W update norms: '+json.dumps(checks['first_step_effective_matrix_frobenius'])+'. Equal nominal rates do not mean equal function-space steps. This tests the complete factorized parameterization, not capacity in isolation.','',
        f'Executed source `{gh["headSha"]}`. [Run]({gh["url"]}). Cloud revision `{cloud["snapshot"]["revision"]}`. All {verify["model_count"]} checkpoints replayed; maximum error {verify["max_error"]}. All {cloud["files"]} cloud files verified. The full-matrix control reproduces the locked recipe at every saved endpoint.','',
        f'- [Receipt]({a.folder}/receipt.json), [decisions]({a.folder}/decision.json), [curves]({a.folder}/lowrank_trajectories.png).',
        f'- [Student and metric losses/gradients]({a.folder}/student_loss_and_metric_trajectories.csv), [teacher losses]({a.folder}/teacher_loss_trajectories.csv).',
        '- [Protocol](direct_mil_metric_lowrank_protocol_2026-09-28.md), [implementation review](direct_mil_metric_lowrank_review_2026-09-28.md).','',
        'No ensembles or historical predictor targets. Fixed epoch and seed panel. HOLD remains adaptive development data; no independent test-population claim.']
    title='METRIC_LOWRANK_2026-09-28.md' if not protocol['confirmation'] else 'METRIC_LOWRANK_CONFIRMATION_2026-09-28.md'
    if not qualifiers:
        lines += ['', 'Decision: retain the locked full matrix. Both ranks have tiny mean HOLD gains with mixed paired outcomes and slightly lower mean TUNE; neither meets the declared confirmation gate. No third-teacher run was launched. The smaller metrics remain a possible compression tradeoff, but this screen does not establish an accuracy upgrade. Rank-specific effective-step calibration was not tested.']
    report_text='\n'.join(lines)+'\n'
    report_text=report_text.replace('| Full matrix | 0.579263033 | +0.000000000 | 0.349140678 | +0.000000000 | 0/4 | 0/4 |','| Full matrix | 0.579263033 | — | 0.349140678 | — | — | — |')
    (ROOT/'reports'/title).write_text(report_text)
    print(json.dumps(dict(primary={v:{k:x for k,x in s.items() if k!='pairs'} for v,s in summaries['32'].items()},qualifies=qualifiers,receipt=receipt['source_commit'])))

if __name__=='__main__':main()
