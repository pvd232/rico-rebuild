"""Archive screen finalists and fixed-endpoint seed confirmation without reselection."""
from pathlib import Path
import argparse,json,statistics,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from summarize_metric_tuning import flatten,csv_write,write
ROOT=Path(__file__).resolve().parents[1]
SCREEN=ROOT/'reports/metric_lowrank_sweep_20260928'
CONFIRM=ROOT/'reports/metric_lowrank_sweep_confirm_20260928'
read=lambda p:json.loads(p.read_text())
mean=statistics.mean


def archive(d):
    results=read(d/'results.json');protocol=read(d/'protocol.json');v=read(d/'runner_verification.json')
    cloud=read(d/'cloud_results.ref.json');gh=read(d/'github_run.json');m=read(d/'model_manifest.json')
    assert v['verified'] and v['metric_diagnostics_verified'] and v['max_error']<1e-6 and cloud['all_cloud_files_verified']
    logs=[];teachers=[]
    for p in sorted((d/'logs').glob('*.json')):
        x=read(p);logs.extend(dict(arm=x['arm'],**x['config'],**flatten(e)) for e in x['epochs'])
    for p in sorted((d/'teachers').glob('*/*/training.json')):
        teachers.extend(dict(teacher_seed=int(p.parent.name),**flatten(e)) for e in read(p)['history'])
    csv_write(d/'student_loss_and_metric_trajectories.csv',logs);csv_write(d/'teacher_loss_trajectories.csv',teachers)
    csv_write(d/'all_endpoints.csv',[{k:x for k,x in row.items() if not isinstance(x,dict)} for row in results['rows']])
    endpoints=[]
    for row in results['rows']:
        rec=next(x for x in m['checkpoints'] if x['config']==row['config']);keys=f'teachers/d128/{row["teacher_seed"]}/keys.npy'
        endpoints.append(dict(**row,checkpoint=cloud['prefix']+rec['path'],checkpoint_sha256=rec['sha256'],teacher_keys=cloud['prefix']+keys,
            teacher_keys_sha256=m['files_sha256'][keys],source_commit=gh['headSha'],github_run=gh['url'],snapshot=cloud['snapshot']))
    receipt=dict(status='Verified optimization experiment; frozen recipe unchanged',source_commit=gh['headSha'],github_run=gh['url'],
        factory='rico.experiments.direct_mil_lowrank_sweep.make_model',training_entrypoint='rico.experiments.direct_mil_lowrank_sweep',
        snapshot=cloud['snapshot'],prefix=cloud['prefix'],phase=protocol['phase'],settings=protocol['settings'],
        teacher_epoch=15,student_limits=protocol['limits'],checkpoints=endpoints,checkpoints_replayed=v['model_count'],
        max_replay_error=v['max_error'],metric_diagnostic_max_error=v['metric_diagnostic_max_error'],cloud_files_verified=cloud['files'],
        selection=protocol['selection'],old_predictor_supervision=False,ensembles=False)
    write(d/'receipt.json',receipt)
    return results,protocol,receipt,logs


def compact(row,settings):
    return dict(variant=row['variant'],student_epoch=row['student_epoch'],**settings[row['variant']],HOLD=row['hold_PD'],TUNE=row['tune_PD'])


def screen():
    result,protocol,receipt,logs=archive(SCREEN);settings=protocol['settings'];rows=result['rows']
    reference=next(r for r in rows if r['variant']=='r0_s1_m003' and r['student_epoch']==32)
    best=lambda rank:sorted((r for r in rows if r['student_epoch']>0 and settings[r['variant']]['rank']==rank),key=lambda r:(-r['hold_PD'],r['student_epoch'],r['variant']))[0]
    sel=dict(screen_verified=True,screen_source=receipt['source_commit'],screen_run=receipt['github_run'],screen_snapshot=receipt['snapshot'],
        selection_rule='Maximum screen HOLD per rank and full matrix; earlier epoch then lexical variant breaks ties',screen_pair=[123460,123460],
        locked_reference=compact(reference,settings),lowrank_finalists=[compact(best(rank),settings) for rank in (8,16)],full_matrix_finalist=compact(best(0),settings))
    write(SCREEN/'selection.json',sel)
    lines=['# Low-rank rate and epoch screen','',
        'One fixed teacher/student pair (123460/123460). This screen selects hyperparameters and endpoints; it is not a multi-seed score estimate. Student scales 0.5/1/2 cross metric/student ratios 0.03/0.1/0.3 for both ranks. Absolute temperature schedule and effective-W penalty 0.1 remain fixed. Three full-matrix controls test student scale and duration.','',
        f'Locked one-pair reference at epoch32: HOLD **{reference["hold_PD"]:.9f}**, TUNE **{reference["tune_PD"]:.9f}**.','',
        '| Setting | Rank | Student scale | Metric/student ratio | HOLD@16 | HOLD@32 | HOLD@48 | HOLD@64 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for variant in protocol['limits']:
        cfg=settings[variant];rr={r['student_epoch']:r for r in rows if r['variant']==variant}
        lines.append(f'| {variant} | {cfg["rank"]} | {cfg["student_scale"]} | {cfg["matrix_rate"]} | '+' | '.join(f'{rr[e]["hold_PD"]:.9f}' for e in (16,32,48,64))+' |')
    lines+=['','## Fixed confirmation finalists','', '| Model | Setting | Epoch | Screen HOLD | Screen TUNE |','|---|---|---:|---:|---:|']
    for label,r in [('Rank8',sel['lowrank_finalists'][0]),('Rank16',sel['lowrank_finalists'][1]),('Full matrix',sel['full_matrix_finalist'])]:
        lines.append(f'| {label} | {r["variant"]} | {r["student_epoch"]} | {r["HOLD"]:.9f} | {r["TUNE"]:.9f} |')
    lines+=['','These settings/endpoints are fixed before confirmation on the remaining five seed pairs. The final report will show confirmation-only and pooled six-pair results, including the locked reference and tuned full-matrix control. No best epoch will be reselected after confirmation.','',
        f'Executed source `{receipt["source_commit"]}`. [Run]({receipt["github_run"]}). All {receipt["checkpoints_replayed"]} checkpoints replayed with maximum error {receipt["max_replay_error"]}; all {receipt["cloud_files_verified"]} cloud files verified.','',
        '- [Selection](metric_lowrank_sweep_20260928/selection.json), [receipt](metric_lowrank_sweep_20260928/receipt.json), [all HOLD/TUNE endpoints](metric_lowrank_sweep_20260928/all_endpoints.csv).',
        '- [Rate/epoch figure](metric_lowrank_sweep_20260928/screen_grid.png), [loss and metric logs](metric_lowrank_sweep_20260928/student_loss_and_metric_trajectories.csv).',
        '- [Protocol](direct_mil_lowrank_sweep_protocol_2026-09-28.md), [review](direct_mil_lowrank_sweep_review_2026-09-28.md).','',
        'HOLD is adaptive development data. Fixed bags and fresh FIT-response training retained. No historical-predictor targets or ensembles. Frozen recipe unchanged.']
    (ROOT/'reports/LOWRANK_OPTIMIZATION_SCREEN_2026-09-28.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,7),layout='constrained')
    grids=[];names=[]
    for rank in (8,16):
        variants=[v for v in protocol['limits'] if settings[v]['rank']==rank]
        grids.append(np.array([[next(r['hold_PD'] for r in rows if r['variant']==v and r['student_epoch']==e)-reference['hold_PD'] for e in (16,32,48,64)] for v in variants])*1000)
        names.append(variants)
    lim=max(abs(x).max() for x in grids)
    for ax,rank,grid,variants in zip(axes,(8,16),grids,names):
        im=ax.imshow(grid,vmin=-lim,vmax=lim,cmap='RdBu',aspect='auto')
        ax.set(xticks=range(4),xticklabels=(16,32,48,64),xlabel='Student endpoint',yticks=range(9),
            yticklabels=[f's={settings[v]["student_scale"]}, m={settings[v]["matrix_rate"]}' for v in variants],title=f'Rank {rank}')
        for i in range(9):
            for j in range(4):ax.text(j,i,f'{grid[i,j]:+.3f}',ha='center',va='center',fontsize=8,color='white' if abs(grid[i,j])>.65*lim else 'black')
    fig.colorbar(im,ax=axes,label='HOLD change versus locked epoch32 (x1000)',shrink=.8)
    fig.suptitle('One-pair screen: student scale s, metric/student ratio m')
    fig.savefig(SCREEN/'screen_grid.png',dpi=160);plt.close(fig)
    print(json.dumps(sel))


def confirmation():
    cr,cp,creceipt,clogs=archive(CONFIRM);sr=read(SCREEN/'results.json');sreceipt=read(SCREEN/'receipt.json');sel=read(SCREEN/'selection.json')
    assert cp['selection']==sel
    rows=sr['rows']+cr['rows'];all_checkpoint_rows=sreceipt['checkpoints']+creceipt['checkpoints']
    choices={'locked':sel['locked_reference'],'full_tuned':sel['full_matrix_finalist'],'rank8':sel['lowrank_finalists'][0],'rank16':sel['lowrank_finalists'][1]}
    picks={label:{(r['teacher_seed'],r['student_seed']):r for r in rows if r['variant']==choice['variant'] and r['student_epoch']==choice['student_epoch']} for label,choice in choices.items()}
    for label,pick in picks.items():assert len(pick)==6,(label,len(pick))
    panels={};pair_rows=[]
    for panel,pairs in [('confirmation',[(t,s) for t in (123460,123461,123462) for s in (123460,123461) if (t,s)!=(123460,123460)]),('pooled',[(t,s) for t in (123460,123461,123462) for s in (123460,123461)])]:
        out={}
        for label,choice in choices.items():
            rr=[picks[label][pair] for pair in pairs]
            dh=[r['hold_PD']-picks['locked'][pair]['hold_PD'] for pair,r in zip(pairs,rr)]
            dt=[r['tune_PD']-picks['locked'][pair]['tune_PD'] for pair,r in zip(pairs,rr)]
            df=[r['hold_PD']-picks['full_tuned'][pair]['hold_PD'] for pair,r in zip(pairs,rr)]
            out[label]=dict(variant=choice['variant'],student_epoch=choice['student_epoch'],n=len(rr),mean_HOLD=mean(r['hold_PD'] for r in rr),mean_TUNE=mean(r['tune_PD'] for r in rr),mean_HOLD_change=mean(dh),mean_TUNE_change=mean(dt),mean_HOLD_change_vs_full_tuned=mean(df),HOLD_wins=sum(x>0 for x in dh),HOLD_wins_vs_full_tuned=sum(x>0 for x in df),worst_HOLD=min(r['hold_PD'] for r in rr))
            if panel=='pooled':
                pair_rows.extend(dict(label=label,teacher_seed=pair[0],student_seed=pair[1],HOLD=r['hold_PD'],TUNE=r['tune_PD'],HOLD_change=h,TUNE_change=t,HOLD_change_vs_full_tuned=f) for pair,r,h,t,f in zip(pairs,rr,dh,dt,df))
        panels[panel]=out
    for label in choices:
        panels['confirmation'][label]['criterion_passed']=label!='locked' and panels['confirmation'][label]['mean_HOLD_change']>0 and panels['confirmation'][label]['HOLD_wins']>=4
    write(CONFIRM/'decision.json',dict(selection=sel,panels=panels,adopted=False));csv_write(CONFIRM/'paired_finalists.csv',pair_rows)
    selected=[]
    for label,choice in choices.items():
        selected.extend(dict(finalist=label,**r) for r in all_checkpoint_rows if r['variant']==choice['variant'] and r['student_epoch']==choice['student_epoch'])
    write(CONFIRM/'finalist_checkpoints.json',selected)
    lines=['# Low-rank optimization: fixed-finalist confirmation','',
        'The student-rate/metric-rate/epoch screen selected one endpoint for each rank and a tuned full-matrix control on teacher123460/student123460. Confirmation trained five other pairs without reselecting endpoints. All models remain single predictors learned from measured FIT responses.','',
        '| Panel | Model | Student scale | Metric ratio | Epoch | Mean HOLD | Change vs locked | Change vs tuned full | Mean TUNE | HOLD wins vs locked |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for panel in panels:
        for label,s in panels[panel].items():
            cfg=choices[label]
            lines.append(f'| {panel} | {label} | {cfg["student_scale"]} | {cfg["matrix_rate"]} | {s["student_epoch"]} | {s["mean_HOLD"]:.9f} | {s["mean_HOLD_change"]:+.9f} | {s["mean_HOLD_change_vs_full_tuned"]:+.9f} | {s["mean_TUNE"]:.9f} | {s["HOLD_wins"]}/{s["n"]} |')
    lines+=['','| Model | Teacher | Student | HOLD | Change vs locked | Change vs tuned full | TUNE |','|---|---|---|---:|---:|---:|---:|']
    for r in pair_rows:lines.append(f'| {r["label"]} | {r["teacher_seed"]} | {r["student_seed"]} | {r["HOLD"]:.9f} | {r["HOLD_change"]:+.9f} | {r["HOLD_change_vs_full_tuned"]:+.9f} | {r["TUNE"]:.9f} |')
    lines+=['','Confirmation criterion (positive five-pair mean, at least4/5 wins vs locked): '+json.dumps({k:v['criterion_passed'] for k,v in panels['confirmation'].items()})+'. This criterion addresses the frozen recipe; the tuned-full comparison is necessary to judge whether low rank itself is useful.','',
        f'Confirmation source `{creceipt["source_commit"]}`. [Run]({creceipt["github_run"]}). Cloud revision `{creceipt["snapshot"]["revision"]}`. All {creceipt["checkpoints_replayed"]} confirmation checkpoints replayed, maximum error {creceipt["max_replay_error"]}; all {creceipt["cloud_files_verified"]} cloud files verified.','',
        '- [Screen and complete grid](LOWRANK_OPTIMIZATION_SCREEN_2026-09-28.md), [fixed selection](metric_lowrank_sweep_20260928/selection.json).',
        '- [Confirmation receipt](metric_lowrank_sweep_confirm_20260928/receipt.json), [all finalist checkpoint hashes](metric_lowrank_sweep_confirm_20260928/finalist_checkpoints.json), [decisions](metric_lowrank_sweep_confirm_20260928/decision.json).',
        '- [Student/metric loss and gradient traces](metric_lowrank_sweep_confirm_20260928/student_loss_and_metric_trajectories.csv), [teacher loss traces](metric_lowrank_sweep_confirm_20260928/teacher_loss_trajectories.csv).','',
        'HOLD is adaptive development data. The six-pair mean includes the screen pair; the five-pair confirmation is reported separately. Repeated seeds do not create an independent perturbation test population. No ensemble, best-seed selection, historical-predictor targets, or automatic frozen-recipe change.']
    (ROOT/'reports/LOWRANK_OPTIMIZATION_CONFIRMATION_2026-09-28.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(panels=panels,selection=sel)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('screen','confirm'));a=p.parse_args()
    screen() if a.phase=='screen' else confirmation()
