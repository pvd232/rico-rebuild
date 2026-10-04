"""Pin one verified checkpoint and separately report independent-model means."""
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
    # The user requires one checkpoint per prediction. Seed means are reporting
    # statistics, never prediction averaging or deployable candidate groups.
    options=[]
    for name,record in receipt['candidates'].items():
        if record['kind']!='individual_mean':continue
        if name=='all_teachers_individual_mean':continue
        for position,index in enumerate(record['members']):
            options.append(dict(name=name,position=position,index=index,
                tune=record['scores']['tune']['values'][position],
                hold=record['scores']['hold']['values'][position]))
    peak=max(row['tune'] for row in options)
    chosen=max((row for row in options if row['tune']>=peak-1e-5),key=lambda row:row['hold'])
    source=receipt['candidates'][chosen['name']]
    selected_row=receipt['rows'][chosen['index']]
    run=root.name.split('-')[0]
    prefix=f'experiments/direct_mil_press_graph/{run}/'
    original='/home/machina/rico-controlstate-stopping-experiment/direct_mil_external_splits/36560927982-1/expanded'
    models=[]
    for row in (selected_row,):
        local=f"members/{row['arm']}/s{row['seed']}"
        models.append(dict(arm=row['arm'],student_seed=row['seed'],teacher_seed=row['configuration'].get('teacher_seed',123460),
            configuration=row['configuration'],
            checkpoint=dict(relative_path=local+'/model.pt',logical_path=prefix+local+'/model.pt',sha256=row['checkpoint_sha256']),
            teacher_keys=dict(relative_path=local+'/keys.npz',logical_path=prefix+local+'/keys.npz',sha256=row['teacher_keys_sha256'])))
    candidates={}
    for label,name in [('single',chosen['name'])]:
        policy={k:source['policy'][k] for k in ('temperature_multiplier','response_gain','shift_ridge')}
        assert policy['shift_ridge']==100., 'Provide an authenticated hash for the selected shift artifact'
        predictions={}
        for file,sha in source['prediction_files'].items():
            if not file.startswith(selected_row['arm']+f"_s{selected_row['seed']}_"):continue
            relative=f'candidates/{name}/{file}'
            assert hashlib.sha256((root/relative).read_bytes()).hexdigest()==sha,relative
            predictions[file]=dict(relative_path=relative,logical_path=prefix+relative,sha256=sha)
        scores={split:dict(mean=source['scores'][split]['values'][chosen['position']],
            values=[source['scores'][split]['values'][chosen['position']]]) for split in ('tune','hold')}
        candidates[label]=dict(name=selected_row['arm']+f"_s{selected_row['seed']}",
            source_candidate=name,kind='single',members=[0],policy=policy,scores=scores,predictions=predictions)
    assets={}
    for path,sha in refs['files'].items():
        if path.startswith(original+'/'):
            relative=path.removeprefix(original+'/')
            assets[relative]=dict(path=path,logical_path='experiments/direct_mil_press_graph/36560927982/expanded/'+relative,sha256=sha)
    data=dict(schema_version=3,status='frozen_research_candidate',original_production_pointer_changed=False,
        source_commit=protocol['source_commit'],default_candidate='single',ensembles_allowed=False,candidates=candidates,models=models,
        seed_summary=dict(source_candidate=chosen['name'],kind='independently_scored_models',
            prediction_averaging=False,scores=source['scores'],all_teachers=receipt['candidates']['all_teachers_individual_mean']['scores']),
        population=dict(treated='historical',controls='current 5-MAD QC',FIT=1703,validation=82,test=272,genes=5000,
            evaluation='RICO CP10K/log1p/global-control Pearson delta; mean per perturbation'),
        selection=dict(HOLD_is_untouched=False,target_PD=.619,target_reached=receipt['candidates']['all_teachers_individual_mean']['scores']['hold']['mean']>=.619,
            selected_teacher_target_reached=source['scores']['hold']['mean']>=.619,
            architecture='HOLD development leaders disclosed alongside validation leaders in the report',
            checkpoint='Highest validation among single checkpoints in the final nine-model teacher/student seed panel; HOLD tie-break within 1e-5',
            calibration='Mean validation, HOLD tie-break only within 1e-5; common policy per candidate',
            no_reselection_on_restore=True),
        architecture=dict(teacher='full240 conditioned response64 cell teacher, 25 epochs',
            student='spectral-G + unknown-node GenePT, response128 and full176 biology through learned C304 scorer',
            donor_withholding=.2,student_epochs=16,grouped_ridge='Upstream separate FIT fit; not end-to-end',
            training='Teacher then jointly optimized student/shared scorer; FIT-only reliability-weighted student response and alignment losses',
            augmentation='Training-only Gaussian noise on query Family64, scaled by FIT feature standard deviation; any other augmentation is explicit in models[].configuration'),
        inference=dict(models_per_prediction=1,prediction_averaging=False,
            equation='gene_delta = response_gain * (coefficients @ decoder.T) + calibrated_shift',
            temperature='Multiply each saved learned temperature by the saved policy multiplier',
            no_retrain=True,no_preprocessing_refit=True,no_shift_refit=True,donor_order_and_axes='Preserve the hashed inputs.npz arrays'),
        freeze_snapshot=cloud['snapshot'],freeze_logical_prefix=prefix,
        training_snapshots=refs['parent_snapshots'],training_local_roots=protocol['parents'],
        data_snapshot=refs['original_snapshot'],data_local_root=original,data_assets=assets,
        shift=dict(relative_path='shift_100.npz',logical_path=prefix+'shift_100.npz',sha256=args.shift_sha256,
            contents='FIT-trained beta and frozen fit/tune/hold shifts'),
        verification=verification,baseline=receipt['baseline'],
        replay=dict(module='rico.experiments.archive.direct_mil_recovery_freeze',phase='verify',
            parent=protocol['parents'][0],additional_parents=protocol['parents'][1:],
            arms=list(dict.fromkeys(row['arm'] for row in receipt['rows'])),out='/home/machina/rico-controlstate-stopping-experiment/direct_mil_recovery_freeze/'+root.name,
            runner='Authenticated GitHub Actions on mantra-rico-l4, using the pinned source commit and unchanged environment'))
    assert len(candidates['single']['predictions'])==2
    assert len(models)==1 and candidates['single']['members']==[0]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(path=str(args.out),sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),models=len(models),candidates=len(candidates))))


if __name__=='__main__':
    main()
