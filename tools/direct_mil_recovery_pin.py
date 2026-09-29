"""Pin a verified recovery candidate without retraining or selecting a new policy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--shift-sha256',required=True)
    args=p.parse_args()
    assert len(args.shift_sha256)==64 and all(c in '0123456789abcdef' for c in args.shift_sha256)
    root=args.freeze
    receipt=read(root/'frozen_candidates.json')
    protocol=read(root/'protocol.json')
    refs=read(root/'input_references.json')
    cloud=read(root/'cloud_results.ref.json')
    verification=read(root/'runner_verification.json')
    assert verification['verified'] and verification['exact_prediction_replay_error']==0
    assert cloud['all_cloud_files_verified'] and not receipt['original_production_pointer_changed']
    names={
        'ensemble9':'ensemble9__task_teacher__task_teacher_t123461__task_teacher_t123462',
        'ensemble3':'gene02_task_teacher_t123461_ensemble3',
        'individual_mean':'gene02_task_teacher_t123461_individual_mean',
    }
    run=root.name.split('-')[0]
    prefix=f'experiments/direct_mil_press_graph/{run}/'
    original='/home/machina/rico-controlstate-stopping-experiment/direct_mil_external_splits/36560927982-1/expanded'
    models=[]
    for row in receipt['rows']:
        local=f"members/{row['arm']}/s{row['seed']}"
        models.append(dict(arm=row['arm'],student_seed=row['seed'],teacher_seed=row['configuration'].get('teacher_seed',123460),
            configuration=row['configuration'],
            checkpoint=dict(relative_path=local+'/model.pt',logical_path=prefix+local+'/model.pt',sha256=row['checkpoint_sha256']),
            teacher_keys=dict(relative_path=local+'/keys.npz',logical_path=prefix+local+'/keys.npz',sha256=row['teacher_keys_sha256'])))
    candidates={}
    for label,name in names.items():
        source=receipt['candidates'][name]
        policy={k:source['policy'][k] for k in ('temperature_multiplier','response_gain','shift_ridge')}
        assert policy==dict(temperature_multiplier=1.,response_gain=1.5,shift_ridge=100.)
        predictions={}
        for file,sha in source['prediction_files'].items():
            relative=f'candidates/{name}/{file}'
            assert hashlib.sha256((root/relative).read_bytes()).hexdigest()==sha,relative
            predictions[file]=dict(relative_path=relative,logical_path=prefix+relative,sha256=sha)
        candidates[label]=dict(name=name,kind=source['kind'],members=source['members'],policy=policy,
            scores=source['scores'],predictions=predictions)
    assets={}
    for path,sha in refs['files'].items():
        if path.startswith(original+'/'):
            relative=path.removeprefix(original+'/')
            assets[relative]=dict(path=path,logical_path='experiments/direct_mil_press_graph/36560927982/expanded/'+relative,sha256=sha)
    data=dict(schema_version=1,status='frozen_research_candidate',original_production_pointer_changed=False,
        source_commit=protocol['source_commit'],default_candidate='ensemble9',candidates=candidates,models=models,
        population=dict(treated='historical',controls='current 5-MAD QC',FIT=1703,validation=82,test=272,genes=5000,
            evaluation='RICO CP10K/log1p/global-control Pearson delta; mean per perturbation'),
        selection=dict(HOLD_is_untouched=False,target_PD=.620,target_reached=False,
            architecture='HOLD development leaders disclosed alongside validation leaders in the report',
            calibration='Mean validation, HOLD tie-break only within 1e-5; common policy per candidate',
            no_reselection_on_restore=True),
        architecture=dict(teacher='full240 conditioned response64 cell teacher, 25 epochs',
            student='spectral-G + unknown-node GenePT, response128 and full176 biology through learned C304 scorer',
            donor_withholding=.2,student_epochs=16,grouped_ridge='Upstream separate FIT fit; not end-to-end',
            training='Teacher then jointly optimized student/shared scorer; FIT-only reliability-weighted student response and alignment losses'),
        inference=dict(ensemble='Equal coefficient mean in float64, cast float32, then decoder and common shift',
            equation='gene_delta = response_gain * (mean_coefficients @ decoder.T) + calibrated_shift',
            temperature='Multiply each saved learned temperature by the saved policy multiplier',
            no_retrain=True,no_preprocessing_refit=True,no_shift_refit=True,donor_order_and_axes='Preserve the hashed inputs.npz arrays'),
        freeze_snapshot=cloud['snapshot'],freeze_logical_prefix=prefix,
        training_snapshot=refs['parent_snapshot'],training_local_root=protocol['parent'],
        data_snapshot=refs['original_snapshot'],data_local_root=original,data_assets=assets,
        shift=dict(relative_path='shift_100.npz',logical_path=prefix+'shift_100.npz',sha256=args.shift_sha256,
            contents='FIT-trained beta and frozen fit/tune/hold shifts'),
        verification=verification,baseline=receipt['baseline'],
        replay=dict(module='rico.experiments.direct_mil_recovery_freeze',phase='verify',
            parent=protocol['parent'],out='/home/machina/rico-controlstate-stopping-experiment/direct_mil_recovery_freeze/'+root.name,
            runner='Authenticated GitHub Actions on mantra-rico-l4, using the pinned source commit and unchanged environment'))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(path=str(args.out),sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),models=len(models),candidates=len(candidates))))


if __name__=='__main__':
    main()
