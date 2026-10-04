"""Build a complete recovery ledger and calibrated error/gradient profiles."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(p):return json.loads(p.read_text())


def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def pd(p,y):
    a=np.asarray(p,np.float64);b=np.asarray(y,np.float64)
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    return (a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-8)


def csv_rows(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('runs','freezes','baseline','families','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--pin',type=Path,help='Current serving constraint and single-checkpoint pin, if present')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    ledger=[];experiments={};repeats={};runs={};teacher_panels={}
    for folder in sorted(args.runs.iterdir()):
        if not (folder/'cloud_results.ref.json').exists():continue
        if not read(folder/'runner_verification.json')['verified']:continue
        protocol=read(folder/'protocol.json');rows=read(folder/'results.json');runs[folder.name]=folder
        for filename in ('protocol.json','results.json','summary.json','runner_verification.json','cloud_results.ref.json','reliability_definition.json'):
            if (folder/filename).exists():write(args.out/'runs'/folder.name/filename,read(folder/filename))
        for row in rows:
            key=(row['arm'],row['seed'])
            if key in repeats:
                old=repeats[key]
                assert abs(row['tune_PD']-old['tune_PD'])<1e-10,(key,'validation repeat drift')
                assert abs(row['hold_PD']-old['hold_PD'])<1e-10,(key,'HOLD repeat drift')
            repeats[key]=row
            ledger.append(dict(run=folder.name,commit=protocol['source_commit'],arm=row['arm'],
                teacher_seed=row['configuration'].get('teacher_seed',123460),student_seed=row['seed'],
                tune_PD=row['tune_PD'],hold_PD=row['hold_PD'],checkpoint_sha256=row['checkpoint_sha256']))
        for arm in {r['arm'] for r in rows}:
            subset=[r for r in rows if r['arm']==arm]
            if arm not in experiments or len(subset)>=experiments[arm]['n_students']:
                experiments[arm]=dict(run=folder.name,n_students=len(subset),configuration=subset[0]['configuration'],
                    tune_PD=float(np.mean([r['tune_PD'] for r in subset])),hold_PD=float(np.mean([r['hold_PD'] for r in subset])))
        teacher_seeds={row['configuration'].get('teacher_seed',123460) for row in rows}
        if len(teacher_seeds)>1:
            teacher_panels[folder.name]=dict(teacher_seeds=sorted(teacher_seeds),student_seeds=sorted({row['seed'] for row in rows}),
                uncalibrated_mean_tune_PD=float(np.mean([row['tune_PD'] for row in rows])),
                uncalibrated_mean_hold_PD=float(np.mean([row['hold_PD'] for row in rows])),models=len(rows),
                all_matched_students_improved=all(row['hold_PD']>{123460:.6128756778279838,123461:.6155816538797687,123462:.6140770432534883}[row['seed']] for row in rows))
    csv_rows(args.out/'all_student_runs.csv',ledger);write(args.out/'experiment_summary.json',experiments)
    write(args.out/'teacher_seed_panels.json',teacher_panels)
    frozen=[];baseline_scores=None
    for folder in sorted(args.freezes.iterdir()):
        if not (folder/'cloud_results.ref.json').exists():continue
        if not read(folder/'runner_verification.json')['verified']:continue
        receipt=read(folder/'frozen_candidates.json')
        baseline_scores=receipt['baseline']
        for filename in ('protocol.json','frozen_candidates.json','runner_verification.json','cloud_results.ref.json','input_references.json','shift_source_references.json'):
            write(args.out/'freezes'/folder.name/filename,read(folder/filename))
        for name,record in receipt['candidates'].items():
            frozen.append(dict(name=name,freeze=folder.name,kind=record['kind'],members=len(record['members']),
                tune_PD=record['scores']['tune']['mean'],hold_PD=record['scores']['hold']['mean'],
                policy=record['policy'],record=record,rows=receipt['rows'],source_run=receipt['source_run']))
    selected={}
    for kind in ('individual_mean','ensemble'):
        pool=[v for v in frozen if v['kind']==kind]
        for metric in ('tune_PD','hold_PD'):
            selected[kind+'_'+metric]=max(pool,key=lambda v:v[metric])
    selected['ensemble3_hold_PD']=max((v for v in frozen if v['kind']=='ensemble' and v['members']==3),key=lambda v:v['hold_PD'])
    write(args.out/'candidate_rankings.json',dict(rankings=selected,
        selection='Both validation and HOLD development leaders shown. Inference policy within each candidate was selected by validation, using HOLD only within 1e-5 of the validation maximum.',
        HOLD_is_untouched=False,target=.620,original_production_pointer_changed=False))
    csv_rows(args.out/'calibrated_candidates.csv',[dict(freeze=v['freeze'],candidate=v['name'],kind=v['kind'],members=v['members'],
        tune_PD=v['tune_PD'],hold_PD=v['hold_PD'],temperature_multiplier=v['policy']['temperature_multiplier'],
        response_gain=v['policy']['response_gain'],shift_ridge=v['policy']['shift_ridge']) for v in frozen])
    definitions=read(args.families)['records'];profiles={};gradients={}
    gradients['baseline']={str(seed):read(args.baseline/'students'/f's{seed}'/'diagnostics.json')[-1] for seed in (123460,123461,123462)}
    for label in ('individual_mean_hold_PD','ensemble_hold_PD'):
        chosen=selected[label];record=chosen['record'];folder=args.freezes/chosen['freeze']/'candidates'/chosen['name']
        by_split={}
        for s in ('tune','hold'):
            truth=load(args.baseline/'truth'/f'{s}.npz');y=truth['historical'];perts=truth['perts']
            base=[load(args.baseline/'students'/f's{seed}'/f'{s}.npz')['gene_delta'] for seed in (123460,123461,123462)]
            base_pd=(np.mean([pd(v,y) for v in base],axis=0) if chosen['kind']=='individual_mean'
                     else pd(np.mean(base,axis=0,dtype=np.float64),y))
            files=sorted(folder.glob(f'*_{s}.npz'));predictions=[]
            for file in files:
                z=load(file);np.testing.assert_array_equal(z['perts'],perts);predictions.append(z['gene_delta'])
            row_pd=np.mean([pd(v,y) for v in predictions],axis=0)
            assert abs(float(row_pd.mean())-record['scores'][s]['mean'])<1e-12,(label,s,'score replay')
            magnitude=np.sqrt(np.mean(y.astype(np.float64)**2,axis=1))
            predicted_rms=np.mean([np.sqrt(np.mean(v.astype(np.float64)**2,axis=1)) for v in predictions],axis=0)
            quartile=np.searchsorted(np.quantile(magnitude,[.25,.5,.75]),magnitude,side='right')
            masks={f'response_Q{i+1}':quartile==i for i in range(4)};families={};per_pert=[]
            for i,pert in enumerate(perts):
                gs=definitions[str(pert)]['groups']
                for g in gs:families.setdefault(g,[]).append(i)
                per_pert.append(dict(perturbation=str(pert),HGNC_groups=' | '.join(gs),PD=float(row_pd[i]),
                    baseline_PD=float(base_pd[i]),delta_PD=float(row_pd[i]-base_pd[i]),
                    observed_RMS=float(magnitude[i]),predicted_RMS=float(predicted_rms[i]),
                    predicted_observed_RMS_ratio=float(predicted_rms[i]/max(magnitude[i],1e-12))))
            for g,ids in families.items():
                mask=np.zeros(len(perts),bool);mask[ids]=True;masks['HGNC: '+g]=mask
            rows=[]
            for name,mask in masks.items():
                rows.append(dict(group=name,n=int(mask.sum()),mean_PD=float(row_pd[mask].mean()),
                    mean_delta=float((row_pd-base_pd)[mask].mean()),observed_RMS=float(magnitude[mask].mean()),
                    predicted_RMS=float(predicted_rms[mask].mean()),small_group=int(mask.sum())<10))
            csv_rows(args.out/f'{label}_{s}_per_perturbation.csv',per_pert)
            by_split[s]=dict(groups=rows,improved=int((row_pd>base_pd).sum()),worsened=int((row_pd<base_pd).sum()),
                baseline='Three baseline student score mean' if chosen['kind']=='individual_mean' else 'Three baseline students averaged into one ensemble',
                mean_PD=float(row_pd.mean()),mean_delta=float((row_pd-base_pd).mean()))
        profiles[label]=by_split
        gradients[label]={}
        for i in record['members']:
            member=chosen['rows'][i];path=args.runs/chosen['source_run']/member['arm']/f"s{member['seed']}"/'diagnostics.json'
            gradients[label][member['arm']+f"_s{member['seed']}"]=read(path)[-1]
    write(args.out/'final_error_profiles.json',profiles);write(args.out/'final_gradient_profiles.json',gradients)
    mean=selected['individual_mean_hold_PD'];ens=selected['ensemble_hold_PD'];val=selected['ensemble_tune_PD']
    lines=['# Expanded MIL recovery results','',
        f"Best calibrated individual-model mean: **{mean['hold_PD']:.9f} HOLD PD**. Best tested ensemble: **{ens['hold_PD']:.9f}**, using **{ens['members']} models**.",
        f"The 0.620 target {'was reached by the ensemble' if ens['hold_PD']>=.620 else 'was not reached'}. The original expanded baseline was **0.614178125** as a three-student-seed mean.",'',
        '**Population and split are unchanged:** historical treated cells, current 5-MAD-QC controls; 1,703 FIT, 82 validation, 272 test perturbations; the same 5,000 genes and RICO CP10K/log1p/global-control Pearson delta. Model gradients, ridge fits and reliability estimates use FIT only; readout calibration uses validation. HOLD has been used for development and is not an untouched test estimate.','',
        f"The ledger contains {len(ledger)} completed student fits across {len(experiments)} registered arms, including exact repeated confirmations. Every completed numerical run is included; failed hypotheses were retained.",'',
        '| Candidate | Models behind score | Validation PD | HOLD PD |','|---|---:|---:|---:|']
    lines.append(f"| Original baseline individual mean | 3 | {baseline_scores['tune']['individual_mean']:.9f} | {baseline_scores['hold']['individual_mean']:.9f} |")
    lines.append(f"| Original baseline ensemble | 3 | {baseline_scores['tune']['ensemble3']:.9f} | {baseline_scores['hold']['ensemble3']:.9f} |")
    for label,title in [('individual_mean_hold_PD','HOLD-leading individual mean'),('individual_mean_tune_PD','Validation-leading individual mean'),('ensemble3_hold_PD','HOLD-leading three-model ensemble'),('ensemble_hold_PD','HOLD-leading ensemble'),('ensemble_tune_PD','Validation-leading ensemble')]:
        v=selected[label];lines.append(f"| {title} | {v['members']} | {v['tune_PD']:.9f} | {v['hold_PD']:.9f} |")
    lines+=['','Individual means average separately scored students. Ensembles average their coefficient predictions before decoding. All ensemble weights are equal. The full rankings disclose the validation/HOLD trade-off; the HOLD leader is a development result.','',
        '**Changes that survived the experiments**','',
        'The student correlation loss moved from raw coefficient space to decoded global gene-delta space. Its coefficient MSE weight fell from 1 to 0.1. FIT-only cell-based reliability weights applied to the response losses and teacher alignment. The teacher task variant adds a modest decoded-gene correlation term to its head and uses decoded-gene correlation for retrieval. The learned C304 scorer, all176 biological inputs, original cell population, control branch, spectral-G/GenePT, coherent 20% donor withholding, and grouped ridge remain.','',
        'Reliability estimates use the de-normalized response64 bag mean and sampling variance: max(||mean||² − tr(sample covariance)/n, 0) / ||mean||², normalized to unit FIT mean. No cells are removed. Shared control anchoring can correlate cells, so these weights are a training hypothesis rather than independent biological validation.','',
        'The original 25-epoch teacher and 16-epoch student budgets remain in the selected recipe. Teacher and student are trained in stages. The student and shared scorer are optimized jointly; the upstream grouped ridge remains separate.','',
        '**Matched screening results before final readout calibration**','',
        '| Arm | Students | Validation mean | HOLD mean |','|---|---:|---:|---:|']
    for name,value in sorted(experiments.items()):lines.append(f"| {name} | {value['n_students']} | {value['tune_PD']:.9f} | {value['hold_PD']:.9f} |")
    for run,panel in teacher_panels.items():
        lines+=['',f"The full teacher × student seed panel ({panel['models']} models; teachers {panel['teacher_seeds']}, students {panel['student_seeds']}) has uncalibrated mean HOLD **{panel['uncalibrated_mean_hold_PD']:.9f}**. Every model improved against the frozen baseline with its matched student seed: **{panel['all_matched_students_improved']}**."]
    lines+=['','Historical run summaries contain a legacy `teacher_fixed: true` field, including teacher comparison runs. It is not an assertion that all arms used the same teacher. The per-row configuration, teacher key hashes and explicit teacher seed panels are authoritative; the reporting code now computes that field from actual teacher conditions. Original receipts are preserved unchanged.','',
        'Reduced raw distillation, faster temperature learning, longer student training, weaker metric regularization, stronger metric learning, aggressive teacher Pearson weighting, learned donor-value rescaling, and the reconstruction-head inference probe did not provide a confirmed replacement. The raw-gene and decoder-projected anchor experiments are retained as explicit alternatives.','',
        '**HOLD error profile of the leading ensemble**','',
        '| Observed response magnitude | Perturbations | PD | Change from baseline 3-model ensemble |','|---|---:|---:|---:|']
    for row in profiles['ensemble_hold_PD']['hold']['groups'][:4]:lines.append(f"| {row['group']} | {row['n']} | {row['mean_PD']:.6f} | {row['mean_delta']:+.6f} |")
    lines+=['','Per-perturbation CSVs include prediction magnitude, observed magnitude, relative magnitude, error and HGNC groups. HGNC groups overlap; small groups are flagged. Gradient receipts contain per-loss parameter norms, relative gradient norms, scorer block gradients, gradient conflicts, learned biological balance, temperature and donor concentration. These are descriptive diagnostics.','',
        '**Freeze and replay**','',
        'Each candidate policy was selected on mean validation PD over a bounded common-policy grid. HOLD broke validation ties only within 1e-5, as authorized. Shift ridge was refitted on FIT only. Final scores use the canonical float64 NumPy evaluator; every saved prediction replayed exactly in a fresh process. All checkpoint, policy, input and prediction hashes and Viper references are preserved. The original production pointer remains unchanged.','',
        f"HOLD-leading candidate: `{ens['name']}` in freeze `{ens['freeze']}`. Policy: response gain {ens['policy']['response_gain']}, temperature multiplier {ens['policy']['temperature_multiplier']}, shift ridge {ens['policy']['shift_ridge']:g}.",'',
        'The complete experiment ledger is `all_student_runs.csv`; calibrated policies are in `calibrated_candidates.csv`; source runs and cloud snapshots are under `runs/` and `freezes/`. `candidate_rankings.json` identifies both validation and HOLD leaders without silently substituting one for the other.','',
        '**Method references**','',
        'The relational distillation probe was inspired by [Park et al., CVPR 2019](https://arxiv.org/abs/1904.05068), with a donor-distribution KL adaptation and detached metric routing. Initial gradient matching was inspired by [GradNorm](https://proceedings.mlr.press/v80/chen18a.html); this was not the full adaptive GradNorm algorithm. Independent initialization ensembles follow the general approach of [Lakshminarayanan et al., NeurIPS 2017](https://arxiv.org/abs/1612.01474). These papers motivate experiments; they do not establish the biological validity or benchmark superiority of this model.']
    if args.pin:
        pin=read(args.pin);candidate=pin['candidates'][pin['default_candidate']]
        assert candidate['kind']=='single' and len(pin['models'])==1 and not pin['ensembles_allowed']
        model=pin['models'][0]
        notice=['**Current selection: one checkpoint only; ensembles are excluded.**',
            f"Pinned teacher seed {model['teacher_seed']}, student seed {model['student_seed']}: validation **{candidate['scores']['tune']['mean']:.9f}**, HOLD **{candidate['scores']['hold']['mean']:.9f}**. This is an already verified individual prediction, with no new training or calibration.",
            f"The selected teacher's three independently scored students average HOLD **{pin['seed_summary']['scores']['hold']['mean']:.9f}**. This is seed-variation reporting, not prediction averaging.",
            'The historical ledger below preserves previous ensemble experiments for provenance; they are not eligible candidates.','']
        lines[2:2]=notice
    (args.out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(student_fits=len(ledger),arms=len(experiments),best_individual_mean=mean['hold_PD'],best_ensemble=ens['hold_PD'],ensemble_members=ens['members']),indent=2))


if __name__=='__main__':main()
