"""Exploratory donor confirmation and FIT-only reconstruction ridge calibration.

Historical student states are read only by the separate calibration process to
measure FIT decoder error. Fresh training consumes one selected scalar penalty,
never historical weights, keys, response predictions or donor distributions.
"""
from __future__ import annotations
import argparse,json,shutil
from pathlib import Path
import numpy as np
import torch
from rico.experiments import direct_mil_varpro_episodic as exp

SOURCE=Path('/home/machina/rico-controlstate-stopping-experiment/varpro_episodic/36403626930-1')
GRID=(1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,.1,.3,1.,3.,10.)
PROTOCOL='reports/direct_mil_donor_ridge_confirm_protocol_2026-09-28.md'
CODE=['src/rico/experiments/direct_mil_donor_ridge_confirm.py',
      '.github/workflows/direct-mil-donor-ridge-confirm.yml',PROTOCOL]

@torch.no_grad()
def calibrate(path):
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    manifest=json.loads(Path('reports/varpro_episodic_20260928/model_manifest.json').read_text())
    read_files={}
    def checked(name):
        f=SOURCE/name;digest=exp.sha(f);assert digest==manifest['files_sha256'][name],name
        read_files[name]=digest;return f
    fit=torch.load(checked('fit_inputs.pt'),map_location=device,weights_only=True)
    target=((fit['memory']-fit['mean'])/fit['std']).double();n=len(target)
    folds=[]
    for seed in (exp.prior.SEED+9419,exp.prior.SEED+9420):
        permutation=torch.randperm(n,generator=torch.Generator().manual_seed(seed)).to(device)
        fold=torch.empty(n,dtype=torch.long,device=device);fold[permutation]=torch.arange(n,device=device)%5;folds.append(fold)
    rows=[]
    for t in exp.TEACHERS:
        for s in exp.STUDENTS:
            name=f'checkpoints/baseline_t{t}_s{s}_student32.pt'
            payload=torch.load(checked(name),map_location=device,weights_only=True)
            model=exp.make_model(device,**payload['config']);model.load_state_dict(payload['state_dict']);model.eval()
            q=model.query(fit['features'],fit['graph']).double();cv={r:[] for r in GRID};mean_cv=[]
            for partition,folds_i in enumerate(folds):
                for fold in range(5):
                    train=folds_i!=fold;test=~train;x,y=q[train],target[train];qm,tm=x.mean(0),y.mean(0)
                    x,y=x-qm,y-tm;cov=x.T@x/len(x);rhs=x.T@y/len(x)
                    mean_mse=float((target[test]-tm).square().mean());mean_cv.append((int(test.sum()),mean_mse))
                    for ridge in GRID:
                        w=torch.linalg.solve(cov+ridge*torch.eye(128,device=device,dtype=torch.float64),rhs)
                        mse=float(((q[test]-qm)@w+tm-target[test]).square().mean())
                        cv[ridge].append(dict(partition=partition,fold=fold,n=int(test.sum()),mse=mse))
            for ridge,rr in cv.items():
                rows.append(dict(teacher_seed=t,student_seed=s,ridge=ridge,
                    cv_mse=sum(z['n']*z['mse'] for z in rr)/sum(z['n'] for z in rr),folds=rr,
                    intercept_cv_mse=sum(k*v for k,v in mean_cv)/sum(k for k,_ in mean_cv)))
            del model,payload,q
    means={r:float(np.mean([z['cv_mse'] for z in rows if z['ridge']==r])) for r in GRID}
    selected=min(GRID,key=lambda r:(means[r],-r));intercept=float(np.mean([z['intercept_cv_mse'] for z in rows if z['ridge']==selected]))
    wins=sum(z['cv_mse']<z['intercept_cv_mse'] for z in rows if z['ridge']==selected)
    qualifies=bool(selected>1e-4 and intercept-means[selected]>=.001 and means[1e-4]-means[selected]>=.001 and wins>=3)
    result=dict(source_run=36403626930,source_path=str(SOURCE),source_files_sha256=read_files,
        grid=list(GRID),partitions=2,folds_per_partition=5,seed_pairs=4,rows=rows,mean_cv_by_ridge={str(r):v for r,v in means.items()},
        selected_ridge=selected,selected_cv_mse=means[selected],original_cv_mse=means[1e-4],intercept_cv_mse=intercept,
        paired_intercept_wins=wins,qualifies_for_fresh_training=qualifies,
        selection_rule='Minimum mean FIT readout CV error across four baseline states and two fivefold partitions; prefer larger ridge for exact ties.',
        fresh_training_gate='Stronger than 1e-4, at least .001 MSE below both fold-intercept and original ridge; beats fold-intercept in at least 3/4 states.',
        hold_or_tune_accessed=False,old_model_supervision=False,
        limitation='Readout-only diagnostic. Student embeddings and fixed upstream preprocessing saw all FIT; this is not end-to-end cross-validation or an unbiased generalization estimate.')
    exp.write(path,result);exp.emit('RIDGE_CALIBRATION',{k:v for k,v in result.items() if k not in ('rows','source_files_sha256')})


def attach(out,calibration,arm):
    cal=json.loads(calibration.read_text());exp.write(out/'ridge_calibration.json',cal)
    p=json.loads((out/'protocol.json').read_text())
    p.pop('promise_rule',None);p.pop('combination_rule',None)
    p.update(extension_arm=arm,extension_protocol=PROTOCOL,
        exploratory_extension=True,original_gate_passed=False,
        followup_reason='Small positive donor-withholding effect in all four original pairs; original .0002 gate was not met.',
        selected_ridge_provenance='FIT-only historical baseline readout diagnostics; scalar hyperparameter only, fresh training in a separate process.',
        confirmation_teacher_seed=123462 if arm=='confirmation' else None)
    exp.write(out/'protocol.json',p)
    pre=json.loads((out/'preflight.json').read_text());pre['ridge_calibration']=cal;exp.write(out/'preflight.json',pre)
    for name in CODE:
        target=out/'code'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,target)
    manifest=json.loads((out/'model_manifest.json').read_text())
    manifest['files_sha256']={str(p.relative_to(out)):exp.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='model_manifest.json'}
    exp.write(out/'model_manifest.json',manifest)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('calibrate','run','verify'))
    p.add_argument('--out',type=Path,required=True);p.add_argument('--calibration',type=Path);p.add_argument('--arm',choices=('confirmation','ridge'),default='confirmation')
    a=p.parse_args()
    if a.command=='calibrate':calibrate(a.out);return
    if a.command=='run':
        assert a.calibration and a.calibration.exists();cal=json.loads(a.calibration.read_text())
        if a.arm=='ridge':
            assert cal['qualifies_for_fresh_training'];exp.RIDGE=cal['selected_ridge']
            exp.run(a.out,('baseline','varpro'),exp.TEACHERS)
        else:exp.run(a.out,('baseline','episodic'),(123462,))
        attach(a.out,a.calibration,a.arm)
    else:
        protocol=json.loads((a.out/'protocol.json').read_text());exp.RIDGE=protocol['varpro']['ridge']
        exp.verify(a.out)

if __name__=='__main__':main()
