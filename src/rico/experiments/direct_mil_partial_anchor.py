"""Compare a full128 versus partial32 observed-response teacher direction anchor.

The student recipe is fixed after the preceding student-objective panel. Both
teacher variants are fresh, with matched initialization and training budgets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments import direct_mil_student_auxiliary as experiment

fade,core,prior,cross=experiment.fade,experiment.core,experiment.prior,experiment.cross
write,emit,sha=experiment.write,experiment.emit,experiment.sha
SEEDS=experiment.SEEDS
STUDENT_VARIANT='baseline'  # Fixed before this experiment is launched.
ARMS={f'd{d}_{STUDENT_VARIANT}_t{t}_s{s}':dict(variant=STUDENT_VARIANT,teacher_seed=t,student_seed=s,anchor_dims=d)
      for d in (128,32) for t in SEEDS for s in SEEDS}
make_model=experiment.make_model


def geometry_summary(out):
    result={}
    for dims in (128,32):
        a,b=[np.load(out/'teachers'/('d'+str(dims))/str(s)/'keys.npy').astype(np.float64) for s in SEEDS]
        mask=~np.eye(len(a),dtype=bool);ga=a@a.T;gb=b@b.T
        u,_,vt=np.linalg.svd(a.T@b,full_matrices=False)
        result[str(dims)]=dict(gram_correlation=float(np.corrcoef(ga[mask],gb[mask])[0,1]),
            raw_mean_cosine=float(np.sum(a*b,1).mean()),
            procrustes_mean_cosine=float(np.sum((a@(u@vt))*b,1).mean()),
            first32_energy_by_seed={str(s):float((k[:,:32]**2).sum(1).mean()) for s,k in zip(SEEDS,(a,b))})
    return result


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    for name in ('teachers','checkpoints','predictions','logs'):(out/name).mkdir()
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    data=prior.load_inputs(out,device);fit=data[0]
    coordinates,target=fade.response_targets(fit,out)
    checks=experiment.preflight(fit,device)
    # The partial loss constrains direction in32 coordinates. It imposes no
    # fixed energy share: log that share to detect suppression of the anchor.
    gen=torch.Generator(device=device).manual_seed(8761)
    raw=torch.randn(16,128,device=device,generator=gen,requires_grad=True)
    keys=F.normalize(raw,dim=1)
    loss=1-F.cosine_similarity(keys[:,:32],coordinates[:16,:32],dim=1).mean()
    gradient,=torch.autograd.grad(loss,raw)
    assert float(gradient[:,:32].norm())>0 and float(gradient[:,32:].abs().max())<1e-7
    checks['partial_anchor_free96_gradient_max']=float(gradient[:,32:].abs().max())
    checks['partial_anchor_first32_gradient_norm']=float(gradient[:,:32].norm())
    write(out/'preflight.json',checks)
    info=json.loads((out/'response_targets.json').read_text())
    with np.load(out/'canonical_response_coordinates.npz') as z:basis=z['basis']
    c=((fit['memory']-fit['mean'])/fit['std']).cpu().numpy().astype(np.float64)
    info.update(partial_anchor='Cosine on first32 key coordinates and first32 FIT SVD coordinates;96 coordinates receive no direct anchor gradient',
                partial32_svd_energy_fraction=float(np.sum((c@basis[:,:32])**2)/np.sum(c**2)),
                fixed_block_energy_constraint=False)
    write(out/'response_targets.json',info)
    write(out/'protocol.json',dict(arms=ARMS,student_variant=STUDENT_VARIANT,teacher_epochs=15,student_epochs=32,
        primary_endpoint=32,secondary_endpoint=16,
        teacher_anchor='Compare full128 cosine with cosine restricted to first32 coordinates; common fading weight1 through5 then linear to0.1 by15',
        no_fixed_block_energy_constraint=True,energy_diagnostic='Log mean squared norm fraction in first32 key coordinates at every teacher epoch',
        selection='Student recipe fixed using preceding panel; teacher dimension comparison fixed before launch; no epoch selection',
        loss_logs='Same per-epoch raw/weighted FIT loss and fixed-probe student-gradient logging as student auxiliary panel',
        fresh_scope='Teacher, student/GNN, learned metric, auxiliary head; fixed inputs retained',
        old_predictor_supervision=False,joint_updates=0,ensembles=False,HOLD_used_for_development=True,HOLD_used_for_checkpoint_selection=False))
    states={}
    for dims in (128,32):
        for t in SEEDS:
            model=make_model(device,STUDENT_VARIANT,t,SEEDS[0],dims)
            states[dims,t]=experiment.train_teacher(model,fit,target,coordinates,out/'teachers'/('d'+str(dims))/str(t),t,dims)
            del model
    write(out/'teacher_geometry.json',geometry_summary(out))
    rows,records,history=experiment.train_students(out,data,states,ARMS)
    reference=json.loads(Path('reports/student_auxiliary_20260928/results.json').read_text())
    anchors=[]
    for row in rows:
        if row['anchor_dims']!=128:continue
        old=next(x for x in reference['rows'] if all(x[k]==row[k] for k in ('variant','teacher_seed','student_seed','student_epoch')))
        score_error=max(abs(row[k]-old[k]) for k in ('hold_PD','tune_PD','temperature'))
        loss_error=abs(row['fit_reference_loss']-old['fit_reference_loss'])
        assert score_error<1e-7 and loss_error<1e-6,(row['config'],score_error,loss_error)
        anchors.append(dict(config=row['config'],max_error=max(score_error,loss_error),score_error=score_error,reference_loss_error=loss_error))
    write(out/'anchor_verification.json',dict(verified=True,max_error=max(x['max_error'] for x in anchors),
        max_score_error=max(x['score_error'] for x in anchors),max_reference_loss_error=max(x['reference_loss_error'] for x in anchors),
        score_tolerance=1e-7,reference_loss_tolerance=1e-6,rows=anchors))
    write(out/'results.json',dict(rows=rows,history=history,
        primary=experiment.summary(rows,32,'anchor_dims'),secondary=experiment.summary(rows,16,'anchor_dims'),
        no_old_predictor_supervision=True,HOLD_used_for_checkpoint_selection=False))
    write(out/'model_manifest.json',dict(checkpoints=records,files_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}))
    emit('COMPLETE',experiment.summary(rows,32,'anchor_dims')['summary'])


verify=experiment.verify


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run','verify'));parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();globals()[args.command](args.out)


if __name__=='__main__':main()
