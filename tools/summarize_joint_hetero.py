"""Summarize independently evaluated checkpoints; never ensemble predictions."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import statistics


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--roots',nargs='+',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    root=Path('/home/machina/rico-controlstate-stopping-experiment')
    baseline={}
    for seed in (123460,123461,123462):
        run='36632180265-1' if seed==123460 else '36632288390-1'
        f=root/'direct_mil_interaction_graph'/run/'mean_cells_farthest192'/f's{seed}'/'result.json'
        baseline[seed]=dict(read(f)['current_policy'],receipt=str(f),receipt_sha256=sha(f))
    rows=[];gradient=[];profiles=[];runs=[]
    for run in args.roots:
        verification=read(run/'runner_verification.json');assert verification['verified']
        protocol=read(run/'protocol.json');preflight=read(run/'preflight.json')
        runs.append(dict(path=str(run),source_commit=protocol['source_commit'],preflight=preflight,
                         verification=verification,cloud=read(run/'cloud_results.ref.json')))
        for row in read(run/'results.json'):
            if row.get('failed'):rows.append(dict(row,run=str(run)));continue
            folder=run/row['arm']/f"s{row['seed']}"
            assert sha(folder/'model.pt')==row['checkpoint_sha256']
            baseline_row=baseline[row['seed']]
            rows.append(dict(row,run=str(run),tune_delta_baseline=row['tune_PD']-baseline_row['tune_PD'],
                             hold_delta_baseline=row['hold_PD']-baseline_row['hold_PD']))
            ds=read(folder/'diagnostics.json');last=ds[-1];steps=read(folder/'step_gradients.json')
            mags=[a for step in steps for a in step.get('activations',[])]
            gradient.append(dict(arm=row['arm'],seed=row['seed'],
                max_gradient_norm=max(s['gradient']['total_norm'] for s in steps),
                clipped_steps=sum(s['clip_factor']<1 for s in steps),
                max_graph_rms=max((m['graph']['rms'] for m in mags if 'graph' in m),default=None),
                max_GenePT_rms=max((m['GenePT_addition']['rms'] for m in mags if 'GenePT_addition' in m),default=None),
                AG_max_multiplier=max((x['multiplier']['abs_max'] for m in mags for rels in m['attention'].values() for x in rels.values()),default=None),
                initial=ds[0],final=last))
            profiles.append(dict(arm=row['arm'],seed=row['seed'],**read(folder/'error_profiles.json')))
    arms=defaultdict(list)
    for row in rows:
        if not row.get('failed'):arms[row['arm']].append(row)
    aggregate={}
    for arm,rs in arms.items():
        aggregate[arm]=dict(n=len(rs),seeds=[v['seed'] for v in rs],
            **{name:statistics.mean(v[name] for v in rs) for name in ('tune_PD','hold_PD','tune_delta_baseline','hold_delta_baseline')},
            hold_seed_sd=statistics.stdev(v['hold_PD'] for v in rs) if len(rs)>1 else None)
    differences=[]
    for seed in (123460,123461,123462):
        by_arm={v['arm']:v for v in rows if v.get('seed')==seed and not v.get('failed')}
        for a,b in (('hetero','interaction'),('hetero_ag','hetero')):
            if a in by_arm and b in by_arm:
                differences.append(dict(seed=seed,contrast=a+' minus '+b,
                    tune=by_arm[a]['tune_PD']-by_arm[b]['tune_PD'],hold=by_arm[a]['hold_PD']-by_arm[b]['hold_PD']))
    result=dict(baseline=baseline,baseline_mean={k:statistics.mean(v[k] for v in baseline.values()) for k in ('tune_PD','hold_PD')},
        rows=rows,aggregate=aggregate,paired_differences=differences,gradient_profiles=gradient,error_profiles=profiles,
        runs=runs,no_ensemble=True,teacher_seed=123460,HOLD_is_development=True)
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:result[k] for k in ('baseline_mean','aggregate','paired_differences')},indent=2))


if __name__=='__main__':main()
