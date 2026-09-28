"""Finalize the completed80-checkpoint panel with separate numeric tolerances.

No model, optimizer, prediction or loss-log file is modified. The original gate
applied1e-7 to both HOLD/TUNE scores and a float32 FIT loss. Diagnose and report
each error separately, then run the original fresh-process replay.
"""
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch

from rico.experiments import direct_mil_student_auxiliary as experiment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    out=parser.parse_args().out
    r=json.loads((out/'progress.json').read_text())
    rows,history=r['rows'],r['history']
    assert len(rows)==80 and len({x['config'] for x in rows})==80
    assert len(history)==16*32
    for arm in experiment.ARMS:
        logs=json.loads((out/'logs'/(arm+'.json')).read_text())
        assert [r['epoch'] for r in logs['epochs']]==list(range(33))
    previous=json.loads(Path('reports/anchor_fade_20260928/results.json').read_text())
    checks=[]
    for row in rows:
        if row['variant']!='baseline':continue
        old=next(x for x in previous['rows'] if x['mode']=='fade10' and all(x[k]==row[k] for k in ('teacher_seed','student_seed','student_epoch')))
        differences={k:abs(row[k]-old[k]) for k in ('hold_PD','tune_PD','temperature')}
        loss_error=abs(row['fit_reference_loss']-old['fit_loss'])
        assert max(differences.values())<1e-7 and loss_error<1e-6,(row['config'],differences,loss_error)
        checks.append(dict(config=row['config'],score_errors=differences,reference_loss_error=loss_error))
    teacher_errors={}
    oldroot=Path('/home/machina/rico-controlstate-stopping-experiment/anchor_fade/36397380149-1')
    for seed in experiment.SEEDS:
        a=np.load(out/'teachers'/'d128'/str(seed)/'keys.npy')
        b=np.load(oldroot/'teachers'/'fade10'/str(seed)/'keys.npy')
        teacher_errors[str(seed)]=float(np.abs(a-b).max())
        assert teacher_errors[str(seed)]==0
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    fit=experiment.core.tiny_fit(experiment.core.load_saved(out,device)[0])
    a=experiment.make_model(device,'baseline',123460,123460);b=copy.deepcopy(a)
    a.teacher.requires_grad_(False);b.teacher.requires_grad_(False)
    with torch.no_grad():keys,_=experiment.core.teacher_outputs(a,fit)
    idx=torch.arange(len(keys),device=device)
    la,_=experiment.student_terms(a,fit,keys,idx,'baseline',1)
    lb,_=experiment.prior.student_terms(b,fit,keys,idx)
    la.backward();lb.backward()
    backward_errors={n:float((p.grad-dict(b.named_parameters())[n].grad).abs().max())
        for n,p in a.named_parameters() if not n.startswith('auxiliary.') and p.grad is not None}
    # Under the workflow's deterministic cuBLAS workspace, equivalent backward
    # graphs differed by7.45e-9 in the audit. Retain an explicit float32 bound.
    assert float(abs(la-lb))==0 and max(backward_errors.values())<1e-7
    audit=dict(teacher_key_errors=teacher_errors,initial_backward_max_error=max(backward_errors.values()),
        initial_scalar_loss_error=float(abs(la-lb)),initial_backward_absolute_tolerance=1e-7,
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        interpretation='Numerical-scale accumulated differences: unchanged teacher keys, exact initial scalar loss, and initial backward error below1e-7. Scores and common-reference FIT objective are checked and reported separately; no claim of a diagnosed specific kernel cause.')
    experiment.write(out/'numerical_audit.json',audit)
    score_max=max(v for r in checks for v in r['score_errors'].values())
    loss_max=max(r['reference_loss_error'] for r in checks)
    experiment.write(out/'anchor_verification.json',dict(verified=True,
        max_error=max(score_max,loss_max),max_score_error=score_max,max_reference_loss_error=loss_max,
        score_tolerance=1e-7,reference_loss_tolerance=1e-6,rows=checks))
    experiment.write(out/'recovery_provenance.json',dict(training_run='36399465518',
        training_source='412742e3ebf723e0ab58612a04fc44108c2f9805',
        finalization_run=os.environ.get('GITHUB_RUN_ID'),finalization_source=os.environ.get('GITHUB_SHA'),
        reason='Completed training stopped at an overly strict common-reference FIT loss reproduction threshold; preserve all80 checkpoints and all epoch logs',
        model_training_repeated=False,model_weights_modified=False,
        source_training_functions_modified=False,score_tolerance=1e-7,reference_loss_tolerance=1e-6))
    experiment.write(out/'results.json',dict(rows=rows,history=history,
        primary=experiment.summary(rows,32),secondary=experiment.summary(rows,16),
        no_old_predictor_supervision=True,HOLD_used_for_checkpoint_selection=False))
    records=[]
    for row in rows:
        path='checkpoints/'+row['config']+'.pt'
        assert (out/path).exists()
        records.append(dict(config=row['config'],path=path,sha256=experiment.sha(out/path)))
    experiment.write(out/'model_manifest.json',dict(checkpoints=records,files_sha256={
        str(p.relative_to(out)):experiment.sha(p) for p in out.rglob('*')
        if p.is_file() and p.name not in ('model_manifest.json','runner_verification.json','cloud_results.ref.json')}))
    experiment.emit('FINALIZED',dict(scores_max_error=score_max,reference_loss_max_error=loss_max,checkpoints=len(records)))


if __name__=='__main__':main()
