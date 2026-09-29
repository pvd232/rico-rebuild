"""Produce descriptive split/seed, gradient and biological-family receipts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    result=read(args.source/'summary.json')
    assert read(args.source/'runner_verification.json')['verified']
    definitions=read(args.source/'profile_definition.json')['records']
    all_profiles={};gradients={};source_hashes={}
    for path in sorted(args.source.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:source_hashes[str(path.relative_to(args.source))]=hashlib.file_digest(stream,'sha256').hexdigest()
    for split in ('strict','expanded'):
        rows=result[split]['rows']
        for subset in ('tune','hold'):
            for population in ('historical','current'):
                arrays=[]
                for row in rows:
                    folder=args.source/split/'students'/f"s{row['seed']}"
                    with np.load(folder/f'errors_{subset}_{population}.npz',allow_pickle=False) as z:
                        arrays.append({k:z[k].copy() for k in z.files})
                first=arrays[0]
                for z in arrays[1:]:
                    np.testing.assert_array_equal(first['perts'],z['perts'])
                    np.testing.assert_array_equal(first['truth_RMS'],z['truth_RMS'])
                pd=np.mean([z['pearson_delta'].astype(np.float64) for z in arrays],axis=0)
                pred=np.mean([z['predicted_RMS'] for z in arrays],axis=0)
                magnitude=first['truth_RMS'];ratio=pred/np.maximum(magnitude,1e-12)
                groups={}
                per_pert=[]
                for i,pert in enumerate(first['perts']):
                    family=definitions[str(pert)]['groups']
                    for name in family:groups.setdefault(name,[]).append(i)
                    per_pert.append(dict(perturbation=str(pert),HGNC_groups=' | '.join(family),
                        mean_PD=float(pd[i]),mean_error=float(1-pd[i]),observed_RMS=float(magnitude[i]),
                        mean_predicted_RMS=float(pred[i]),predicted_observed_RMS_ratio=float(ratio[i])))
                name=f'{split}_{subset}_{population}'
                with (args.out/f'{name}.csv').open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(per_pert[0]),lineterminator="\n");writer.writeheader();writer.writerows(per_pert)
                profiles=[]
                for group,indices in groups.items():
                    ix=np.array(indices)
                    profiles.append(dict(family=group,n=len(ix),mean_PD=float(pd[ix].mean()),
                        mean_error=float((1-pd[ix]).mean()),observed_RMS=float(magnitude[ix].mean()),
                        magnitude_ratio=float(ratio[ix].mean()),small_group=len(ix)<10))
                all_profiles[name]=sorted(profiles,key=lambda row:row['mean_PD'])
        gradients[split]={}
        for row in rows:
            folder=args.source/split/'students'/f"s{row['seed']}"
            d=read(folder/'diagnostics.json')[-1]
            gradients[split][str(row['seed'])]={k:d[k] for k in
                ('geometry','gradient_groups','W_column_gradients','scorer_input_gradient_rms',
                 'component_mean_squared_norms','donors','raw_teacher_cosine')}
    write(args.out/'family_error_profiles.json',dict(profiles=all_profiles,
        interpretation='Mean of per-student per-perturbation scores, not ensemble predictions. HGNC groups overlap. Descriptive only.',
        source_definition_sha256=source_hashes['profile_definition.json']))
    write(args.out/'final_gradient_norms.json',gradients)
    write(args.out/'source_hashes.json',source_hashes)
    write(args.out/'summary.json',result)
    write(args.out/'cloud_results.ref.json',read(args.source/'cloud_results.ref.json'))
    write(args.out/'runner_verification.json',read(args.source/'runner_verification.json'))
    lines=['# Frozen MIL on strict and expanded released splits','',
        'All scores below are three-student-seed means with one fixed teacher seed. These are not ensemble scores. No model, loss, readout or training-budget search was performed.','',
        '**Authoritative population: historical treated cells plus current 5-MAD-QC controls. All reported PD below uses this definition.**','',
        '| Training membership | FIT | Validation | Test | Mean test PD | Change from original |',
        '|---|---:|---:|---:|---:|---:|',
        '| Original MIL | 1427 | 357 | 273 | 0.591080484 | — |']
    for split,n in (('strict',733),('expanded',1703)):
        a=result[split]['aggregate'];value=a['hold_historical_PD']['mean']
        lines.append(f"| {split} | {n} | 82 | 272 | {value:.9f} | {value-.5910804841005716:+.9f} |")
    delta=result['expanded_minus_strict']
    lines+=['',f"Expanded minus strict, with identical evaluation membership: **{delta['hold_historical_PD']:+.9f} PD**.",'',
        'The original frozen MIL three-student-seed mean remains 0.591080484 on its original 1427/357/273 split. Differences against that number include a change in evaluation membership. The strict-to-expanded comparison above isolates the training-membership change under the fixed recipe.','',
        'Evaluation uses RICO CP10K/log1p/global-control Pearson delta. The 82 perturbations are validation; the 272 perturbations are test. A secondary current-QC population cross-check is retained in the raw audit receipts and is not the model definition or selection target.','',
        '| Split | Student seed | Validation PD | Test PD |',
        '|---|---:|---:|---:|']
    for split in ('strict','expanded'):
        for r in result[split]['rows']:
            lines.append(f"| {split} | {r['seed']} | {r['tune_historical_PD']:.9f} | {r['hold_historical_PD']:.9f} |")
    lines+=['', 'Each split refits its response frame, supervised Family64, teacher and student on FIT, using only FIT donors and observed graph responses. Frozen external biological maps and graph topology are reused; the authenticated control branches are already fitted to their respective memberships. Strict leaves 970 catalog perturbations without observed responses. Expanded adds those 970 to training.','',
        'Preserved recipe: full240 FiLM, response64 teacher cells, 25 teacher epochs with fading response anchor, spectral-G/GenePT, full176 C304 learned biological balance, 20% coherent donor withholding, reconstruction loss, 16 student epochs, the frozen learning-rate schedule, response gain 1, shift ridge 10000. Grouped ridge remains upstream.','',
        'All six students and both teachers replayed exactly in fresh processes. Full artifacts and input SHA256 references are in the linked Viper snapshot. The original serving baseline was not replaced by these benchmark fits.','',
        'The CSVs contain per-perturbation errors, response magnitudes and HGNC groups. `family_error_profiles.json` provides overlapping biological-family summaries; `final_gradient_norms.json` retains relative gradient and parameter norms, block contributions, learned balance and temperatures.','',
        '[Training and replay run](https://github.com/pvd232/rico-rebuild/actions/runs/36560927982).']
    (args.out/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
