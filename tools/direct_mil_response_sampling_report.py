"""Compile verified response-aware sampling runs; average scores only."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(p):
    return json.loads(p.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('roots',type=Path,nargs='+');p.add_argument('--control',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();records=[];runs=[]
    for root in args.roots:
        verification=read(root/'runner_verification.json');assert verification['verified']
        cloud=read(root/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
        runs.append(dict(run=root.name,verification=verification,cloud=cloud,results_sha256=hashlib.sha256((root/'results.json').read_bytes()).hexdigest()))
        records.extend((root,row) for row in read(root/'results.json'))
    bases={row['seed']:(root,row) for root,row in records if row['arm']=='mean_cells_resample192'}
    all_control=[]
    for seed,(_,row) in bases.items():
        old=read(args.control/'mean_cells_resample192'/f's{seed}'/'result.json')
        assert row['current_policy_prediction_sha256']==old['current_policy_prediction_sha256'],'Uniform control changed'
        old=read(args.control/'mean_cells_all'/f's{seed}'/'result.json')
        all_control.append(dict(seed=seed,TUNE=old['current_policy']['tune_PD'],HOLD=old['current_policy']['hold_PD']))
    arms=defaultdict(list);profiles=defaultdict(lambda:defaultdict(list));teachers={}
    for root,row in records:
        mode=row['arm'].removeprefix('mean_cells_');folder=root/row['arm']/f"s{row['seed']}"
        teacher=root/('teacher_cell_'+mode);diags=read(folder/'diagnostics.json')
        base_root,base=bases[row['seed']]
        bprofiles=read(base_root/base['arm']/f"s{row['seed']}"/'current_policy/error_profiles.json')
        for split,values in read(folder/'current_policy/error_profiles.json').items():
            reference={v['group']:v for v in bprofiles[split]}
            for v in values:
                if v['n']>=10:profiles[mode][(split,v['group'])].append(dict(v,delta_uniform=v['mean_PD']-reference[v['group']]['mean_PD']))
        arms[mode].append(dict(seed=row['seed'],run=root.name,TUNE=row['current_policy']['tune_PD'],HOLD=row['current_policy']['hold_PD'],
            delta_TUNE=row['current_policy']['tune_PD']-base['current_policy']['tune_PD'],
            delta_HOLD=row['current_policy']['hold_PD']-base['current_policy']['hold_PD'],
            checkpoint_sha256=row['checkpoint_sha256'],teacher_keys_sha256=row['teacher_keys_sha256'],
            prediction_sha256=row['current_policy_prediction_sha256'],student_final_geometry=diags[-1]['geometry'],
            student_final_relative_gradients={loss:{group:stats['relative_norm'] for group,stats in groups.items()} for loss,groups in diags[-1]['gradient_groups'].items()}))
        if mode not in teachers:
            td=read(teacher/'diagnostics.json')[-1]
            teachers[mode]=dict(metrics=read(teacher/'teacher_diagnostics.json'),
                max_gradient_norm=max(r['max_gradient_norm'] for r in read(teacher/'history.json')),
                gradient_accumulation_parity=read(teacher/'gradient_accumulation_parity.json'),
                final_relative_gradients={loss:{group:stats['relative_norm'] for group,stats in groups.items()} for loss,groups in td['gradient_groups'].items()})
    results={}
    for name,rows in arms.items():
        rows.sort(key=lambda q:q['seed']);assert [q['seed'] for q in rows]==sorted(bases)
        results[name]=dict(rows=rows,mean_TUNE=mean(q['TUNE'] for q in rows),mean_HOLD=mean(q['HOLD'] for q in rows),
            mean_delta_TUNE=mean(q['delta_TUNE'] for q in rows),mean_delta_HOLD=mean(q['delta_HOLD'] for q in rows),
            error_profiles=[dict(split=key[0],group=key[1],n=values[0]['n'],mean_PD=mean(v['mean_PD'] for v in values),
                mean_delta_uniform=mean(v['delta_uniform'] for v in values),seed_deltas=[v['delta_uniform'] for v in values],
                predicted_RMS=mean(v['predicted_RMS'] for v in values),truth_RMS=values[0]['truth_RMS']) for key,values in profiles[name].items()])
    result=dict(runs=runs,teacher_seed=123460,student_seeds=sorted(bases),arms=results,teachers=teachers,
        all_cell_control=dict(rows=all_control,mean_HOLD=mean(v['HOLD'] for v in all_control),mean_TUNE=mean(v['TUNE'] for v in all_control)),
        sampling_diagnostics=read(args.roots[0]/'sampling_diagnostics.json'),full_cell_statistics=True,
        full_cell_final_keys=True,uniform_control_exact_replay=True,prediction_averaging=False)
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2)+'\n')
    for name,a in results.items():print(name,a['mean_TUNE'],a['mean_HOLD'],a['mean_delta_HOLD'])


if __name__=='__main__':main()
