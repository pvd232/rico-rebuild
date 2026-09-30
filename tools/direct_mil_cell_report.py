"""Summarize verified cell experiments; average scores, never predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def read(path):
    return json.loads(path.read_text())


def summarize(roots):
    arms=defaultdict(list);teachers={};runs=[]
    for root in roots:
        verified=read(root/'runner_verification.json');assert verified['verified']
        protocol=read(root/'cell_protocol.json');full=protocol.get('full_cell_statistics',False)
        cloud=read(root/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
        runs.append(dict(run=root.name,cloud=cloud,verification=verified,
            results_sha256=hashlib.sha256((root/'results.json').read_bytes()).hexdigest()))
        for row in read(root/'results.json'):
            label=row['arm'].removeprefix('mean_cells_')+('_full_stats' if full else '_frozen_stats')
            folder=root/row['arm']/f"s{row['seed']}"
            diagnostics=read(folder/'diagnostics.json')
            arms[label].append(dict(seed=row['seed'],run=root.name,
                TUNE=row['current_policy']['tune_PD'],HOLD=row['current_policy']['hold_PD'],
                checkpoint_sha256=row['checkpoint_sha256'],teacher_keys_sha256=row['teacher_keys_sha256'],
                prediction_sha256=row['current_policy_prediction_sha256'],
                profiles=read(folder/'current_policy/error_profiles.json'),
                student_geometry_final=diagnostics[-1]['geometry'],
                student_gradient_groups_final=diagnostics[-1]['gradient_groups']))
        for folder in sorted(root.glob('teacher_cell_*')):
            key=folder.name+('_full_stats' if full else '_frozen_stats')
            if key in teachers:continue
            item=dict(contract=read(folder/'cell_contract.json'),metrics=read(folder/'teacher_diagnostics.json'))
            if (folder/'history.json').exists():
                history=read(folder/'history.json')
                item['coverage_by_epoch']=[dict(epoch=h['epoch'],coverage=h['coverage']) for h in history]
                item['maximum_gradient_norm']=max(h['max_gradient_norm'] for h in history)
                item['gradient_accumulation_parity']=read(folder/'gradient_accumulation_parity.json')
                item['gradients']=read(folder/'diagnostics.json')
            teachers[key]=item
    baseline={q['seed']:q for q in arms['fixed192_frozen_stats']}
    assert set(baseline)=={123460,123461,123462}
    output={}
    for arm,rows in arms.items():
        rows.sort(key=lambda q:q['seed']);assert [q['seed'] for q in rows]==sorted(baseline)
        profiles={}
        for split in ('tune','hold'):
            members=defaultdict(list)
            for row in rows:
                base={q['group']:q for q in baseline[row['seed']]['profiles'][split]}
                for group in row['profiles'][split]:
                    b=base[group['group']];assert group['n']==b['n']
                    members[group['group']].append(dict(n=group['n'],PD=group['mean_PD'],
                        delta=group['mean_PD']-b['mean_PD'],predicted_RMS=group['predicted_RMS'],truth_RMS=group['truth_RMS']))
            profiles[split]=[dict(group=name,n=values[0]['n'],mean_PD=mean(q['PD'] for q in values),
                mean_delta=mean(q['delta'] for q in values),seed_deltas=[q['delta'] for q in values],
                predicted_RMS=mean(q['predicted_RMS'] for q in values),truth_RMS=values[0]['truth_RMS']) for name,values in members.items()]
        clean=[{k:v for k,v in row.items() if k!='profiles'} for row in rows]
        output[arm]=dict(rows=clean,mean_TUNE=mean(q['TUNE'] for q in rows),mean_HOLD=mean(q['HOLD'] for q in rows),
            HOLD_seed_SD=stdev(q['HOLD'] for q in rows),
            mean_delta_TUNE=mean(q['TUNE']-baseline[q['seed']]['TUNE'] for q in rows),
            mean_delta_HOLD=mean(q['HOLD']-baseline[q['seed']]['HOLD'] for q in rows),profiles=profiles)
    return dict(teacher_seed=123460,student_seeds=sorted(baseline),prediction_averaging=False,
        population='Historical treated cells + current 5-MAD-QC controls',FIT=1703,TUNE=82,HOLD=272,
        policy=dict(temperature_multiplier=.975,response_gain=2.,shift_ridge=100.),
        interpretation='Paired developmental comparisons; three student seeds share each teacher; HOLD has been used for development',
        runs=runs,arms=output,teachers=teachers)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('roots',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True);p.add_argument('--full-details',action='store_true')
    args=p.parse_args();result=summarize(args.roots);args.out.parent.mkdir(parents=True,exist_ok=True)
    if not args.full_details:
        result['detail_locations']='Full gradients and all HGNC groups are in each hash-verified Viper run; use --full-details for all descriptive groups.'
        for arm in result['arms'].values():
            for row in arm['rows']:
                gradients=row.pop('student_gradient_groups_final')
                row['relative_gradients_final']={loss:{group:stats['relative_norm'] for group,stats in groups.items()
                    if group in ('student','matrix','GenePT')} for loss,groups in gradients.items()}
            arm['profiles']={split:[g for g in groups if g['n']>=10] for split,groups in arm['profiles'].items()}
        for teacher in result['teachers'].values():
            if 'gradients' in teacher:
                teacher['relative_gradients']=[dict(epoch=d['epoch'],perturbations=d['perturbations'],
                    groups={loss:{group:stats['relative_norm'] for group,stats in groups.items()}
                        for loss,groups in d['gradient_groups'].items()}) for d in teacher.pop('gradients')]

    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for name,data in result['arms'].items():
        print(f"{name}: TUNE={data['mean_TUNE']:.9f} HOLD={data['mean_HOLD']:.9f} delta={data['mean_delta_HOLD']:+.9f}")


if __name__=='__main__':main()
