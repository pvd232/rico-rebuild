"""Report the complete single-model mean sprint, with no prediction averaging."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


RUNS=['36596020401','36597036279','36597501203','36598243320','36599203525','36599806883','36600640096']


def read(p):return json.loads(p.read_text())


def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')


def csv_write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def load(p):
    with np.load(p,allow_pickle=False) as d:return {k:d[k] for k in d.files}


def pd(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    return (a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-8)


def summarize(rows):
    return {s:dict(mean=float(np.mean([r[s] for r in rows])),
                   standard_deviation=float(np.std([r[s] for r in rows],ddof=1)) if len(rows)>1 else None,
                   minimum=min(r[s] for r in rows),maximum=max(r[s] for r in rows)) for s in ('tune_PD','hold_PD')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('runs','freeze','previous_freeze','baseline','families','pin','out'):p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
    p.add_argument('--extra-runs',nargs='*',default=[])
    p.add_argument('--other-receipts',type=Path)
    p.add_argument('--previous-calibration',type=Path)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    ledger=[];experiments={}
    for run in [*RUNS,*args.extra_runs]:
        folder=args.runs/(run+'-1')
        cloud=read(folder/'cloud_results.ref.json');verification=read(folder/'runner_verification.json')
        assert cloud['all_cloud_files_verified'] and verification['verified']
        rows=read(folder/'results.json');protocol=read(folder/'protocol.json')
        for name in ('protocol.json','results.json','summary.json','runner_verification.json','cloud_results.ref.json','reliability_definition.json'):
            write(args.out/'receipts'/folder.name/name,read(folder/name))
        for row in rows:
            policy=row['fixed_policy']
            ledger.append(dict(run=folder.name,commit=protocol['source_commit'],arm=row['arm'],teacher_seed=row['configuration'].get('teacher_seed',123460),
                student_seed=row['seed'],tune_PD=policy['tune_PD'],hold_PD=policy['hold_PD'],checkpoint_sha256=row['checkpoint_sha256']))
        for arm in dict.fromkeys(r['arm'] for r in rows):
            selected=[r for r in rows if r['arm']==arm]
            experiments[arm]=dict(run=folder.name,students=len(selected),configuration=selected[0]['configuration'],
                **summarize([r['fixed_policy'] for r in selected]))
    csv_write(args.out/'all_student_runs.csv',ledger);write(args.out/'experiment_summary.json',experiments)
    frozen=read(args.freeze/'frozen_candidates.json');pin=read(args.pin)
    assert read(args.freeze/'runner_verification.json')['verified']
    assert read(args.freeze/'cloud_results.ref.json')['all_cloud_files_verified']
    for name in ('protocol.json','input_references.json','shift_source_references.json','frozen_candidates.json','selections.json','calibration_grid.json','runner_verification.json','cloud_results.ref.json'):
        write(args.out/'freeze'/name,read(args.freeze/name))
    if args.previous_calibration:
        for name in ('protocol.json','calibration_grid.json','frozen_candidates.json','runner_verification.json','cloud_results.ref.json'):
            write(args.out/'calibration_history'/args.previous_calibration.name/name,read(args.previous_calibration/name))
    previous=read(args.previous_freeze/'frozen_candidates.json');families=read(args.families)
    write(args.out/'profile_definition.json',families)
    profiles={};gradients={};previous_gradients={};gradrows=[]
    selected_group=pin['seed_summary']['source_candidate']
    for label in ['all_teachers_individual_mean',selected_group]:
        record=frozen['candidates'][label];by_split={}
        for split in ('tune','hold'):
            truth=load(args.baseline/'truth'/f'{split}.npz');y=truth['historical'];perts=truth['perts']
            new_scores=[];old_scores=[];new_rms=[];old_rms=[]
            for pos,index in enumerate(record['members']):
                row=frozen['rows'][index];name=row['arm']+f"_s{row['seed']}_{split}.npz"
                path=args.freeze/'candidates'/label/name
                assert hashlib.sha256(path.read_bytes()).hexdigest()==record['prediction_files'][name]
                z=load(path);np.testing.assert_array_equal(z['perts'],perts)
                d=pd(z['gene_delta'],y);assert abs(float(d.mean())-record['scores'][split]['values'][pos])<1e-12
                new_scores.append(d);new_rms.append(np.sqrt(np.mean(z['gene_delta'].astype(np.float64)**2,axis=1)))
                t=row['configuration'].get('teacher_seed',123460)
                old_arm='gene02_task_teacher'+(f'_t{t}' if t!=123460 else '')
                old=load(args.previous_freeze/'candidates'/(old_arm+'_individual_mean')/f"s{row['seed']}_{split}.npz")
                np.testing.assert_array_equal(old['perts'],perts)
                old_scores.append(pd(old['gene_delta'],y));old_rms.append(np.sqrt(np.mean(old['gene_delta'].astype(np.float64)**2,axis=1)))
            # Average diagnostic scalars only: every PD above was scored independently.
            mean=np.mean(new_scores,axis=0);baseline=np.mean(old_scores,axis=0)
            nr=np.mean(new_rms,axis=0);br=np.mean(old_rms,axis=0);magnitude=np.sqrt(np.mean(y.astype(np.float64)**2,axis=1))
            bins=np.searchsorted(families['FIT_response_RMS_quintile_boundaries'],magnitude,side='right')
            masks={f'FIT_response_Q{i+1}':bins==i for i in range(5)};groups={};per_pert=[]
            for i,pert in enumerate(perts):
                gs=families['records'][str(pert)]['groups']
                for g in gs:groups.setdefault(g,[]).append(i)
                per_pert.append(dict(perturbation=str(pert),HGNC_groups=' | '.join(gs),PD=float(mean[i]),previous_PD=float(baseline[i]),
                    delta_PD=float(mean[i]-baseline[i]),observed_RMS=float(magnitude[i]),predicted_RMS=float(nr[i]),previous_predicted_RMS=float(br[i]),
                    predicted_observed_RMS_ratio=float(nr[i]/max(magnitude[i],1e-12))))
            for g,ids in groups.items():
                mask=np.zeros(len(perts),bool);mask[ids]=True;masks['HGNC: '+g]=mask
            records=[]
            for name,mask in masks.items():
                if not mask.any():continue
                records.append(dict(group=name,n=int(mask.sum()),PD=float(mean[mask].mean()),delta_PD=float((mean-baseline)[mask].mean()),
                    observed_RMS=float(magnitude[mask].mean()),predicted_RMS=float(nr[mask].mean()),small_group=int(mask.sum())<10))
            by_split[split]=dict(groups=records,mean_PD=float(mean.mean()),previous_mean_PD=float(baseline.mean()),delta_PD=float((mean-baseline).mean()),
                improved=int((mean>baseline).sum()),worsened=int((mean<baseline).sum()),
                comparison='Matched teacher/student models; each recipe uses its own saved calibrated policy. Scores, never predictions, are averaged.')
            csv_write(args.out/f'{label}_{split}_per_perturbation.csv',per_pert)
        profiles[label]=by_split
    all_record=frozen['candidates']['all_teachers_individual_mean']
    for index in all_record['members']:
        row=frozen['rows'][index];folder=args.runs/Path(row['source_parent']).name/row['arm']/f"s{row['seed']}"
        label=row['arm']+f"_s{row['seed']}";d=read(folder/'diagnostics.json')[-1];gradients[label]=d
        teacher_seed=row['configuration'].get('teacher_seed',123460)
        previous_arm='gene02_task_teacher'+(f'_t{teacher_seed}' if teacher_seed!=123460 else '')
        previous_gradients[label]=read(args.runs/'36568073820-1'/previous_arm/f"s{row['seed']}"/'diagnostics.json')[-1]
        for loss,gs in d['gradient_groups'].items():
            for group,stats in gs.items():gradrows.append(dict(model=label,loss=loss,parameter_group=group,**stats))
    write(args.out/'gradient_profiles.json',gradients);csv_write(args.out/'relative_gradients.csv',gradrows)
    write(args.out/'previous_gradient_profiles.json',previous_gradients)
    gradient_comparison={name:{key:{label:float(np.mean([v[name][key] for v in values.values()]))
        for label,values in [('previous',previous_gradients),('selected',gradients)]} for key in keys}
        for name,keys in [('geometry',['family_interaction_ratio','temperature','W_condition','W_change_norm']),
                          ('scorer_input_gradient_rms',['family','interaction','response'])]}
    write(args.out/'gradient_comparison.json',gradient_comparison)
    write(args.out/'error_profiles.json',profiles)
    other=[]
    if args.other_receipts:
        for folder in sorted(args.other_receipts.iterdir()):
            for file in folder.glob('*.json'):write(args.out/'other_receipts'/folder.name/file.name,read(file))
            other.append(folder.name)
    selected=frozen['candidates'][selected_group];all_scores=all_record['scores'];single=pin['candidates']['single']
    lines=['# Single-model mean recovery','',
        f"Full three-teacher × three-student mean: **{all_scores['hold']['mean']:.9f} HOLD PD**. The selected checkpoint's fixed-teacher three-student mean is **{selected['scores']['hold']['mean']:.9f}**.",
        f"The requested 0.619 mean {'was reached' if all_scores['hold']['mean']>=.619 else 'was not reached'}. One frozen checkpoint scores **{single['scores']['hold']['mean']:.9f}**; that is a single score, not the seed mean.",'',
        'No prediction averaging is used. Seed means summarize independently evaluated single checkpoints. Teacher blocks share training conditions, so the nine scores are not nine independent biological replicates.','',
        'The historical treated-cell population, current 5-MAD-QC controls, 1,703 FIT / 82 validation / 272 HOLD split, 5,000-gene axis, and RICO CP10K/log1p/global-control Pearson delta remain fixed. Full176 biology, the learned C304 scorer, spectral-G/GenePT, and the separate upstream grouped ridge remain. HOLD is a development set after these searches.','',
        '## Frozen scores','',
        '| Teacher | Independent students | Validation mean | HOLD mean | Temperature multiplier | Response gain | Shift ridge |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,rec in frozen['candidates'].items():
        lines.append(f"| {name} | {len(rec['members'])} | {rec['scores']['tune']['mean']:.9f} | {rec['scores']['hold']['mean']:.9f} | {rec['policy']['temperature_multiplier']} | {rec['policy']['response_gain']} | {rec['policy']['shift_ridge']} |")
    lines+=['','A common inference policy is selected by mean validation PD within each row, with the requested HOLD tie-break only within 1e-5. The all-teacher row uses one policy for all nine checkpoints. The three fixed-teacher rows can select different policies.','',
        '## What changed','',
        'Training-only Gaussian noise on query Family64, with standard deviation 0.6 times each FIT feature standard deviation, is applied to both the student encoder and the query side of the shared scorer. Donor identities, teacher inputs, graph topology, target responses, and inference features remain unchanged. This is a regularization hypothesis, not a calibrated biological uncertainty model. Additional selected configuration fields, if any, are explicit in the frozen receipt.','',
        'At the unchanged gain 1.5 / shift ridge 100 / temperature multiplier 1.0 policy, this noise-only recipe improved all nine matched checkpoints: mean HOLD 0.617057877 → 0.618354162 (+0.001296285). The full panel is in the run receipts.','',
        '## Complete matched screening ledger','',
        f'{len(ledger)} fresh student fits are listed below, plus four continuation fits in the separate teacher-refinement diagnostic. Every row uses the same fixed comparison readout (gain 1.5, shift ridge 100, saved temperature ×1.0); final calibrated scores above are a separate comparison. Single-seed screens are not seed-mean confirmations.','',
        '| Arm | Students | Validation mean | HOLD mean |','|---|---:|---:|---:|']
    for arm,rec in experiments.items():lines.append(f"| {arm} | {rec['students']} | {rec['tune_PD']['mean']:.9f} | {rec['hold_PD']['mean']:.9f} |")
    lines+=['','Readout density correction, residual correction and learned affine readouts also failed to beat the original single-checkpoint readout. Joint teacher refinement failed despite verified task-gradient routing (VJP versus direct-autograd relative error 2.75e-7). Their full receipts are under `other_receipts`; they are not silently excluded from the search history.','',
        'Longer budgets, larger/deeper students, decoder-weighted reconstruction, reliability floors, noise on only one pathway, extra response/biology scaling, and the tested loss/batch/withholding changes did not provide a confirmed additive gain.','',
        '## Gradients and error profile','',
        'All models record loss-specific gradient norms, parameter norms, relative gradient norms, update norms, scorer input gradients, metric-block gradients, temperatures, metric condition numbers, family/interaction scales, and retrieval mass. Raw distillation updates the student; retrieval updates the shared scorer. Zero scorer gradients from raw distillation are intentional. `relative_gradients.csv` and `gradient_profiles.json` retain the exact values.','',
        f"The mean learned Family/interaction amplitude ratio changes from {gradient_comparison['geometry']['family_interaction_ratio']['previous']:.4f} to {gradient_comparison['geometry']['family_interaction_ratio']['selected']:.4f}. The final mean metric condition number is {gradient_comparison['geometry']['W_condition']['selected']:.4f}. This supports a change in learned weighting; it does not establish the cause of the score gain. Complete paired values are in `gradient_comparison.json`.",'',
        'The table compares calibrated nine-model score means against matched previous checkpoints using their saved policies. It averages per-model errors, never gene predictions. Magnitude thresholds come from FIT.','',
        '| Response band | Perturbations | HOLD PD | Change | Observed RMS | Predicted RMS |','|---|---:|---:|---:|---:|---:|']
    h=profiles['all_teachers_individual_mean']['hold']
    for row in h['groups']:
        if row['group'].startswith('FIT_'):lines.append(f"| {row['group']} | {row['n']} | {row['PD']:.6f} | {row['delta_PD']:+.6f} | {row['observed_RMS']:.5f} | {row['predicted_RMS']:.5f} |")
    lines+=['',f"{h['improved']} HOLD perturbations improve and {h['worsened']} worsen in mean per-model PD. HGNC groups overlap; groups with fewer than ten targets are flagged, and family differences are descriptive rather than causal.",'',
        '| HGNC family (n≥10) | Perturbations | HOLD PD | Change |','|---|---:|---:|---:|']
    for row in sorted((r for r in h['groups'] if r['group'].startswith('HGNC:') and r['n']>=10),key=lambda r:r['delta_PD']):
        lines.append(f"| {row['group']} | {row['n']} | {row['PD']:.6f} | {row['delta_PD']:+.6f} |")
    lines+=['','## Reproducibility','',
        f"Freeze run: https://github.com/pvd232/rico-rebuild/actions/runs/{args.freeze.name.split('-')[0]}. Fresh-process replay matched every saved selected prediction exactly. All source artifacts and Viper snapshot files are SHA256 authenticated.",'',
        f"Single-checkpoint receipt: `{args.pin.name}`. SHA256: `{hashlib.sha256(args.pin.read_bytes()).hexdigest()}`. The receipt saves one checkpoint, its exact teacher keys, inference policy, population, donor/gene axes, and original input snapshot. Restore without retraining, refitting preprocessing, or replacing the saved inference temperature. The original production pointer is unchanged.",'']
    (args.out/'RESULTS.md').write_text('\n'.join(lines))
    write(args.out/'summary.json',dict(target=.619,selected_teacher_scores=selected['scores'],all_teacher_scores=all_scores,
        target_reached=all_scores['hold']['mean']>=.619,selected_teacher_target_reached=selected['scores']['hold']['mean']>=.619,
        single_checkpoint_scores=single['scores'],prediction_averaging=False,fresh_student_fits=len(ledger),other_runs=other,
        selected_configuration=pin['models'][0]['configuration'],HOLD_is_untouched=False))
    print(json.dumps(read(args.out/'summary.json'),indent=2))


if __name__=='__main__':main()
