"""Record paired metric screen, full per-epoch losses and reproducible receipts."""
from pathlib import Path
import csv,json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'reports/metric_tuning_20260928'
read=lambda p:json.loads(p.read_text())
mean=statistics.mean


def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')


def flatten(obj,prefix=''):
    result={}
    for key,value in obj.items():
        key=prefix+key
        if isinstance(value,dict):result.update(flatten(value,key+'.'))
        elif isinstance(value,list):result[key]=json.dumps(value,separators=(',',':'))
        else:result[key]=value
    return result


def csv_write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)


def main():
    result=read(D/'results.json');protocol=read(D/'protocol.json');verify=read(D/'runner_verification.json')
    cloud=read(D/'cloud_results.ref.json');manifest=read(D/'model_manifest.json');gh=read(D/'github_run.json')
    assert verify['verified'] and verify['metric_diagnostics_verified'] and cloud['all_cloud_files_verified']
    settings=protocol['settings'];summaries={}
    for epoch in (16,32):
        rr=[r for r in result['rows'] if r['student_epoch']==epoch]
        control={(r['teacher_seed'],r['student_seed']):r for r in rr if r['variant']=='reference'};summary={}
        for v in settings:
            rows=[r for r in rr if r['variant']==v]
            pairs=[dict(teacher_seed=r['teacher_seed'],student_seed=r['student_seed'],HOLD=r['hold_PD'],TUNE=r['tune_PD'],
                HOLD_change=r['hold_PD']-control[r['teacher_seed'],r['student_seed']]['hold_PD'],
                TUNE_change=r['tune_PD']-control[r['teacher_seed'],r['student_seed']]['tune_PD']) for r in rows]
            summary[v]=dict(mean_HOLD=mean(r['hold_PD'] for r in rows),mean_TUNE=mean(r['tune_PD'] for r in rows),
                worst_HOLD=min(r['hold_PD'] for r in rows),best_HOLD=max(r['hold_PD'] for r in rows),
                mean_HOLD_change=mean(r['HOLD_change'] for r in pairs),mean_TUNE_change=mean(r['TUNE_change'] for r in pairs),
                HOLD_wins=sum(r['HOLD_change']>0 for r in pairs),TUNE_wins=sum(r['TUNE_change']>0 for r in pairs),pairs=pairs)
        for v,s in summary.items():
            s['qualifies_for_confirmation']=v!='reference' and s['mean_HOLD_change']>=.0002 and s['HOLD_wins']>=3 and s['worst_HOLD']>=summary['reference']['worst_HOLD']-.0001
        summaries[str(epoch)]=summary
    logs=[];teachers=[]
    for p in sorted((D/'logs').glob('*.json')):
        x=read(p);logs.extend(dict(arm=x['arm'],**x['config'],**flatten(e)) for e in x['epochs'])
    for p in sorted((D/'teachers').glob('*/*/training.json')):teachers.extend(flatten(e) for e in read(p)['history'])
    csv_write(D/'student_loss_and_metric_trajectories.csv',logs);csv_write(D/'teacher_loss_trajectories.csv',teachers)
    means=[]
    for v in settings:
        for epoch in range(33):
            rr=[r for r in logs if r['variant']==v and r['epoch']==epoch];row=dict(variant=v,epoch=epoch)
            for key in rr[0]:
                if key.startswith(('full_fit.','minibatch.','gradient_probe.','metric.')) and all(isinstance(r.get(key),(float,int)) for r in rr):row[key]=mean(r[key] for r in rr)
            means.append(row)
    csv_write(D/'mean_loss_and_metric_trajectories.csv',means)
    endpoints=[]
    for row in result['primary']['rows']:
        rec=next(r for r in manifest['checkpoints'] if r['config']==row['config']);keys=f'teachers/d128/{row["teacher_seed"]}/keys.npy'
        endpoints.append(dict(**row,checkpoint=cloud['prefix']+rec['path'],checkpoint_sha256=rec['sha256'],
            teacher_keys=cloud['prefix']+keys,teacher_keys_sha256=manifest['files_sha256'][keys]))
    receipt=dict(status='Research screen; no automatic recipe adoption',source_commit=gh['headSha'],github_run=gh['url'],
        factory='rico.experiments.direct_mil_metric_tuning.make_model',training_entrypoint='rico.experiments.direct_mil_metric_tuning',
        snapshot=cloud['snapshot'],prefix=cloud['prefix'],settings=settings,teacher_epoch=15,student_primary_epoch=32,
        teacher_cell_bags='Fixed original selected response64 bags, cap192',full_fading_anchor=True,donor_withholding=.2,
        ridge=.01,reconstruction_weight=.1,old_predictor_supervision=False,ensembles=False,
        primary_checkpoints=endpoints,checkpoints_replayed=verify['model_count'],max_replay_error=verify['max_error'],
        metric_diagnostic_max_error=verify['metric_diagnostic_max_error'],cloud_files_verified=cloud['files'])

    recovery_path=D/'recovery_provenance.json'
    if recovery_path.exists():
        recovery=read(recovery_path)
        receipt['recovery']={k:v for k,v in recovery.items() if k!='preserved_files_sha256'}
        receipt['preserved_files_count']=len(recovery['preserved_files_sha256'])
    write(D/'receipt.json',receipt)
    qualifiers=[v for v,s in summaries['32'].items() if s['qualifies_for_confirmation']]
    write(D/'decision.json',dict(primary=summaries['32'],secondary=summaries['16'],qualifies_for_confirmation=qualifiers,adopted=False))
    csv_write(D/'endpoint_summary.csv',[dict(variant=v,**{k:z for k,z in s.items() if k!='pairs'}) for v,s in summaries['32'].items()])
    groups=[('Geometry penalty',['reference','penalty0','penalty001','penalty003','penalty03']),
        ('Matrix learning rate',['reference','matrix_lr003','matrix_lr03']),
        ('Temperature learning',['reference','temperature_fixed','temperature_slow'])]
    labels={'reference':'Reference','penalty0':'lambda 0','penalty001':'lambda .01','penalty003':'lambda .03','penalty03':'lambda .3',
        'matrix_lr003':'Matrix rate .03','matrix_lr03':'Matrix rate .3','temperature_fixed':'Fixed .115','temperature_slow':'Temperature rate .01'}
    colors=dict(zip(settings,['#222222','#0072B2','#009E73','#D55E00','#CC79A7','#56B4E9','#E69F00','#8C564B','#9467BD']))
    for filename,panels in [
        ('metric_geometry_and_gradients.png', [('metric.condition_number','Matrix condition number'),('metric.matrix_gradient.geometry_to_response_norm_ratio','Penalty / response W-gradient norm'),('metric.full_fit_donors.effective_donors_mean','FIT effective donors')]),
        ('loss_and_temperature_trajectories.png',[('full_fit.alignment_raw','Raw student alignment loss'),('full_fit.reconstruction_raw','Raw standardized reconstruction MSE'),('metric.temperature','Learned temperature')])]:
        fig,axes=plt.subplots(3,3,figsize=(14,10),layout='constrained')
        for col,(title,variants) in enumerate(groups):
            for row,(key,ylabel) in enumerate(panels):
                ax=axes[row,col]
                for v in variants:
                    rr=[r for r in means if r['variant']==v];ax.plot([r['epoch'] for r in rr],[r[key] for r in rr],label=labels[v],color=colors[v],lw=1.6)
                ax.set(xlabel='Student epoch',ylabel=ylabel);ax.grid(alpha=.2)
                if row==0:ax.set_title(title);ax.legend(fontsize=8)
        fig.suptitle('Mean of four paired trajectories; fixed bags and full fading anchor')
        fig.savefig(D/filename,dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,(title,variants) in zip(axes,groups):
        for i,v in enumerate(variants):
            pairs=summaries['32'][v]['pairs'];y=[r['HOLD_change']*1000 for r in pairs]
            ax.scatter([i-.12+j*.08 for j in range(4)],y,color=colors[v],s=22)
            ax.plot([i-.17,i+.17],[mean(y)]*2,color=colors[v],lw=3)
        ax.axhline(0,color='gray',lw=1);ax.axhline(.2,color='gray',lw=.8,ls='--')
        ax.set(xticks=range(len(variants)),xticklabels=[labels[v] for v in variants],ylabel='Paired HOLD change (x 1000)',title=title)
        ax.tick_params(axis='x',labelrotation=35);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Fixed epoch32; dots are paired runs, bars are means (not confidence intervals)')
    fig.savefig(D/'paired_hold_changes.png',dpi=170);plt.close(fig)
    lines=['# Learned metric tuning: penalty, matrix rate and temperature','',
        'Nine single-factor settings on the current fresh recipe, with two newly trained teachers crossed with two freshly initialized students. Fixed response64 cell bags; full128 fading teacher anchor; random20% donor withholding; exact reconstruction ridge0.01 and weight0.1. No ensembles or historical predictor supervision. Primary student epoch32; epoch16 is secondary.','',
        '| Setting | Mean HOLD | HOLD change | Mean TUNE | HOLD wins | TUNE wins | Confirmation gate |',
        '|---|---:|---:|---:|---:|---:|---|']
    for v,s in summaries['32'].items():lines.append(f'| {v} | {s["mean_HOLD"]:.9f} | {s["mean_HOLD_change"]:+.9f} | {s["mean_TUNE"]:.9f} | {s["HOLD_wins"]}/4 | {s["TUNE_wins"]}/4 | {s["qualifies_for_confirmation"]} |')
    lines+=['','Gate: mean HOLD gain>=0.0002, at least3/4 paired wins, and worst HOLD no more than0.0001 below reference. Qualifying settings: '+(', '.join(qualifiers) if qualifiers else 'none')+'. No automatic recipe adoption.','',
        '## Metric diagnostics at epoch32','',
        '| Setting | Temperature | Min singular value | Max singular value | Penalty/response W-gradient norm | Gradient cosine | FIT effective donors |',
        '|---|---:|---:|---:|---:|---:|---:|']
    diagnostic_keys=['metric.temperature','metric.singular_min','metric.singular_max','metric.matrix_gradient.geometry_to_response_norm_ratio','metric.matrix_gradient.response_geometry_cosine','metric.full_fit_donors.effective_donors_mean']
    for v in settings:
        r=next(r for r in means if r['variant']==v and r['epoch']==32)
        lines.append('| '+v+' | '+' | '.join(f'{r[k]:.6f}' if k in r else 'undefined (zero gradient)' for k in diagnostic_keys)+' |')
    lines+=['','The metric probe uses actual masked FIT retrieval on a fixed set of128 queries; geometry gradient includes the declared lambda. Cosines with zero penalty gradient are undefined. Donor counts here use the complete FIT leave-one-out path. These are FIT-local diagnostics, not OOS accuracy measures. The fit_reference_loss recorded with checkpoint metrics always uses the common lambda0.1 reference; actual lambda-specific losses are in the logs.','',
        '## Paired epoch32 comparisons','', '| Setting | Teacher | Student | HOLD | HOLD change | TUNE change |','|---|---|---|---:|---:|---:|']
    for v,s in summaries['32'].items():
        for r in s['pairs']:lines.append(f'| {v} | {r["teacher_seed"]} | {r["student_seed"]} | {r["HOLD"]:.9f} | {r["HOLD_change"]:+.9f} | {r["TUNE_change"]:+.9f} |')
    lines+=['','## Verification and receipt','',
        f'Completion/replay source `{gh["headSha"]}`. [GitHub run]({gh["url"]}). Cloud revision `{cloud["snapshot"]["revision"]}`.',
        'The initial run at source88ef381a002af36f74a6595e663f4d8d0bd91548 stopped after boot-disk exhaustion. Recovery preserved98 checkpoints and19 completed trajectories; only the interrupted and remaining arms continued. Eight reference epochs replayed with identical model and AdamW states before recovery. Original and recovery sources are pinned in recovery_provenance.json.',
        f'All {verify["model_count"]} saved checkpoints replayed, including metric diagnostics; maximum error {verify["max_error"]}. All {cloud["files"]} cloud files individually verified. Reference optimizer split and loss matched exactly; full reference curves reproduced the preceding recipe on the new runner.','',
        '- [Receipt](metric_tuning_20260928/receipt.json), [paired decisions](metric_tuning_20260928/decision.json), [settings and protocol](direct_mil_metric_tuning_protocol_2026-09-28.md), [implementation review](direct_mil_metric_tuning_review_2026-09-28.md).',
        '- [All student loss and metric trajectories](metric_tuning_20260928/student_loss_and_metric_trajectories.csv), [mean trajectories](metric_tuning_20260928/mean_loss_and_metric_trajectories.csv), [teacher losses](metric_tuning_20260928/teacher_loss_trajectories.csv).',
        '- [Paired HOLD figure](metric_tuning_20260928/paired_hold_changes.png), [metric geometry and gradients](metric_tuning_20260928/metric_geometry_and_gradients.png), [losses and temperature](metric_tuning_20260928/loss_and_temperature_trajectories.png).','',
        'HOLD is adaptive development data. Four seed pairs are not four independent teachers or an untouched test set. No per-arm best checkpoint or best seed was selected. Fixed bags remain the baseline; the separate resampling experiment improved half-bag stability while lowering HOLD by0.000595 on average.']
    (ROOT/'reports/METRIC_TUNING_2026-09-28.md').write_text('\n'.join(lines).rstrip()+'\n')
    print(json.dumps(dict(primary=summaries['32'],qualifiers=qualifiers,receipt=dict(source=gh['headSha'],cloud=cloud['snapshot']['revision'],checkpoints=verify['model_count'],error=verify['max_error'])),indent=2))

if __name__=='__main__':main()
