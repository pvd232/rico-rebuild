"""Matched rank-8/rank-16 identity-residual metrics versus the locked full matrix."""
from __future__ import annotations
import argparse, json, math, shutil, socket, time, os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize
from rico.experiments import direct_mil_metric_tuning as screen

exp=screen.exp
engine,core,prior,cross,base,fade=exp.engine,exp.core,exp.prior,exp.cross,exp.base,exp.fade
write,emit,sha,cpu=exp.write,exp.emit,exp.sha,exp.cpu
TEACHERS=exp.TEACHERS; STUDENTS=exp.STUDENTS
SETTINGS={name:dict(penalty=.1,matrix_rate=.03,temperature_rate=.1,rank=rank)
          for name,rank in [('matrix_lr003',0),('lowrank8',8),('lowrank16',16)]}
screen.SETTINGS.update(SETTINGS)
CODE=screen.CODE+['src/rico/experiments/direct_mil_metric_lowrank.py',
    '.github/workflows/direct-mil-metric-lowrank.yml',
    'reports/direct_mil_metric_lowrank_protocol_2026-09-28.md',
    'reports/direct_mil_metric_lowrank_review_2026-09-28.md']


class IdentityResidual(nn.Module):
    def __init__(self, rank, seed, device):
        super().__init__()
        # Private CPU generator: no change to teacher/student or CUDA RNG streams.
        generator=torch.Generator().manual_seed(seed+9183)
        q,_=torch.linalg.qr(torch.randn(192,16,generator=generator,dtype=torch.float64),mode='reduced')
        self.u=nn.Parameter(torch.zeros(192,rank,device=device))
        self.v=nn.Parameter(q[:,:rank].float().to(device).contiguous())

    def forward(self, identity):
        return identity+self.u@self.v.T


def make_model(device,variant,teacher_seed,student_seed,anchor_dims=128):
    model=exp.make_model(device,'combined',teacher_seed,student_seed,anchor_dims)
    rank=SETTINGS[variant]['rank']
    if rank:
        model.matrix.requires_grad_(False)
        parametrize.register_parametrization(model,'matrix',IdentityResidual(rank,student_seed,device))
    return model


def metric_parameters(model):
    if parametrize.is_parametrized(model,'matrix'):
        return list(model.parametrizations.matrix[0].parameters())
    return [model.matrix]


def optimizer(model,variant,lr=.001):
    setting=SETTINGS[variant]
    return torch.optim.AdamW([
        dict(params=list(model.student.parameters())+list(model.auxiliary.parameters()),lr=lr,weight_decay=.0001),
        dict(params=metric_parameters(model),lr=lr*setting['matrix_rate'],weight_decay=0.),
        dict(params=[model.log_temperature],lr=lr*setting['temperature_rate'],weight_decay=0.)],fused=True)


def terms(*args,**kwargs):
    with parametrize.cached():
        return screen.terms(*args,**kwargs)


def full_losses(model,fit,keys,variant,epoch):
    with torch.no_grad():
        model.eval();idx=torch.arange(len(keys),device=keys.device)
        return {k:float(v) for k,v in terms(model,fit,keys,idx,variant,epoch)[1].items()}


def metric_diagnostic(model,fit,keys,idx,variant,episode):
    # Cache the effective W so autograd differentiates the W actually used by
    # retrieval and geometry; a freshly recomputed parametrization is disconnected.
    with parametrize.cached():
        result=screen.metric_diagnostic(model,fit,keys,idx,variant,episode)
        hidden=episode.hide(idx,torch.Generator(device=idx.device).manual_seed(prior.SEED+7441))
        with torch.no_grad():q=exp.student_query(model,fit,idx,episode,hidden)
        pred,_=exp.retrieve(model,fit,keys,q,idx,hidden)
        response=F.mse_loss(pred,fit['memory'][idx])+.2*(1-base.rowcorr_t(pred,fit['memory'][idx]).mean())
        params=metric_parameters(model)
        gr=torch.autograd.grad(response,params,retain_graph=True)
        gg=torch.autograd.grad(.1*model.proximity(),params)
        flat=lambda xs:torch.cat([x.flatten() for x in xs])
        a,b=flat(gr),flat(gg);norm=a.norm()*b.norm()
        result['trainable_metric_gradient']=dict(response_norm=float(a.norm()),geometry_weighted_norm=float(b.norm()),
            response_geometry_cosine=float((a*b).sum()/norm) if float(norm)>1e-20 else None)
        with torch.no_grad():
            w=model.matrix.detach().double().cpu();delta=w-torch.eye(192,dtype=torch.float64)
            sv=torch.linalg.svdvals(delta);rank=SETTINGS[variant]['rank']
            result.update(rank_constraint=rank,trainable_metric_parameters=sum(p.numel() for p in params),
                correction_frobenius=float(delta.norm()),correction_singular_values=sv.tolist(),
                correction_rank_above_1e_6=int((sv>1e-6).sum()),factor_norms=[float(p.norm()) for p in params])
            if rank:assert float(sv[rank])<1e-6,float(sv[rank])
    return result


def preflight(fit,context,episode,device):
    checks=exp.preflight(fit,context,episode,device)
    a=screen.make_model(device,'matrix_lr003',TEACHERS[0],STUDENTS[0])
    b=make_model(device,'matrix_lr003',TEACHERS[0],STUDENTS[0])
    a.teacher.requires_grad_(False);b.teacher.requires_grad_(False);a.eval();b.eval()
    with torch.no_grad():keys,_=core.teacher_outputs(a,fit)
    idx=torch.arange(128,device=device);hidden=episode.hide(idx,torch.Generator(device=device).manual_seed(8317))
    old,_=screen.terms(a,fit,keys,idx,'matrix_lr003',1,episode,hidden)
    new,_=terms(b,fit,keys,idx,'matrix_lr003',1,episode,hidden)
    torch.testing.assert_close(old,new,atol=0,rtol=0)
    oa=screen.optimizer(a,'matrix_lr003');ob=optimizer(b,'matrix_lr003')
    old.backward();new.backward()
    for model in (a,b):torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
    oa.step();ob.step();assert cross.equal_state(a.state_dict(),b.state_dict())
    init=make_model(device,'matrix_lr003',TEACHERS[0],STUDENTS[0]);init.teacher.requires_grad_(False);init.eval()
    first_steps={}
    for variant in SETTINGS:
        m=make_model(device,variant,TEACHERS[0],STUDENTS[0]);m.teacher.requires_grad_(False);m.eval();opt=optimizer(m,variant)
        for attr in ('teacher','student','auxiliary'):assert cross.equal_state(getattr(m,attr).state_dict(),getattr(init,attr).state_dict())
        assert torch.equal(m.matrix,init.matrix) and float(m.proximity())==0
        expected,_=terms(init,fit,keys,idx,'matrix_lr003',1,episode,hidden)
        loss,_=terms(m,fit,keys,idx,variant,1,episode,hidden)
        torch.testing.assert_close(loss,expected,atol=0,rtol=0)
        loss.backward();params=metric_parameters(m)
        assert params[0].grad is not None and float(params[0].grad.norm())>0
        if SETTINGS[variant]['rank']:assert float(params[1].grad.norm())==0
        before=m.matrix.detach().clone();torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);opt.step()
        first_steps[variant]=float((m.matrix.detach()-before).norm());assert first_steps[variant]>0
        opt.zero_grad(set_to_none=True);loss,_=terms(m,fit,keys,idx,variant,1,episode,hidden);loss.backward()
        assert all(p.grad is not None and float(p.grad.norm())>0 for p in params)
        if SETTINGS[variant]['rank']:
            assert m.parametrizations.matrix.original.grad is None
            with parametrize.cached():
                w=m.matrix;u,v=params;gw,gu,gv=torch.autograd.grad(m.proximity(),(w,u,v))
                torch.testing.assert_close(gu,gw@v,atol=1e-7,rtol=1e-5)
                torch.testing.assert_close(gv,gw.T@u,atol=1e-7,rtol=1e-5)
        saved={n:p.grad.clone() if p.grad is not None else None for n,p in m.named_parameters()}
        diag=metric_diagnostic(m,fit,keys,idx,variant,episode)
        for n,p in m.named_parameters():assert (p.grad is None) if saved[n] is None else torch.equal(p.grad,saved[n]),n
        assert diag['hidden_donor_weight_max']==0
        assert all(p.grad is None for p in m.teacher.parameters())
    checks.update(locked_optimizer_one_step_exact=True,identical_initial_predictions_and_losses=True,
        identical_teacher_student_initialization=True,zero_u_orthonormal_v=True,both_factors_receive_gradients_after_first_update=True,
        effective_matrix_gram_penalty_pullback_verified=True,diagnostics_do_not_mutate_gradients=True,
        first_step_effective_matrix_frobenius=first_steps)
    return checks


def reference_rows():
    names=['reports/metric_tuning_20260928/results.json','reports/metric_rate_confirm_20260928/results.json']
    return [row for name in names for row in json.loads(Path(name).read_text())['rows'] if row['variant']=='matrix_lr003']


def run(out,confirm=False):
    exp.RIDGE=.01
    out.mkdir(parents=True,exist_ok=False)
    for n in ('teachers','checkpoints','predictions','logs','readouts'):(out/n).mkdir()
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    data=prior.load_inputs(out,device);fit,context=data[:2];episode=exp.EpisodeGraph(fit,context,out)
    coordinates,target=fade.response_targets(fit,out)
    checks=preflight(fit,context,episode,device);write(out/'preflight.json',checks);emit('PREFLIGHT',checks)
    arms={f'{v}_t{t}_s{s}':dict(variant=v,teacher_seed=t,student_seed=s,anchor_dims=128) for v in SETTINGS for t in TEACHERS for s in STUDENTS}
    protocol=dict(arms=arms,settings=SETTINGS,teacher_epochs=15,student_epochs=32,primary_endpoint=32,secondary_endpoint=16,
        teacher_anchor='Full128, weight1 through5, linear to.1 at15; fixed cell bags; frozen during student training',
        student_alignment_weight=1.,reconstruction=dict(ridge=.01,weight=.1,scope='Exact affine full-FIT decoder, ordinary graph; training only'),
        donor_withholding=.2,metric='W=I+UV^T for ranks8/16; learned U and V; shared queries/donors; same effective-W Gram penalty',
        initialization='U=0, V orthonormal columns of private-seed CPU float64 QR; rank8 nested in rank16; frozen original I',
        optimizer_caveat='Same nominal factor/full-matrix LR is not the same effective W step; matrix movement logged, no pure-capacity causal claim',
        initial_temperature=.115,student_lr='1e-3 through8,3e-4 through16,1e-4 through32',rates_relative_to_student=True,
        confirmation=confirm,confirmation_gate='Screen mean HOLD gain>=.0002, >=3/4 wins, worst-score decline<=.0001; then compare qualifying ranks to full on teacher123462 with both students',
        training_splits=['fit'],old_predictor_supervision=False,ensembles=False,joint_updates=0,
        HOLD_used_for_development=True,HOLD_used_for_checkpoint_selection=False,
        locked_receipt='configs/frozen_direct_mil_fresh_metric_rate003_2026-09-28.json',
        host=socket.gethostname(),torch=torch.__version__,gpu=torch.cuda.get_device_name())
    write(out/'protocol.json',protocol)
    states={}
    for t in TEACHERS:
        model=make_model(device,'matrix_lr003',t,STUDENTS[0]);states[t]=engine.train_teacher(model,fit,target,coordinates,out/'teachers'/'d128'/str(t),t,128);del model
    probe=torch.randperm(len(fit['memory']),generator=torch.Generator().manual_seed(prior.SEED+8701))[:128].to(device)
    write(out/'gradient_probe.json',dict(indices=probe.cpu().tolist(),scope='Fixed FIT128 and hidden donors; student, effective W, and factor gradients; no optimizer updates',teacher_frozen=True))
    rows,records,history=[],[],[];anchors=[];reference=reference_rows()
    for arm,config in arms.items():
        v,t,s=(config[k] for k in ('variant','teacher_seed','student_seed'));setting=SETTINGS[v];started=time.monotonic()
        model=make_model(device,**config);initial=out/('initial_'+arm+'.pt')
        if initial.exists():assert cross.equal_state(cpu(model.state_dict()),torch.load(initial,map_location='cpu',weights_only=True))
        else:torch.save(cpu(model.state_dict()),initial)
        model.teacher.load_state_dict(states[t]);model.teacher.requires_grad_(False);model.eval()
        with torch.no_grad():keys,_=core.teacher_outputs(model,fit)
        opt=optimizer(model,v);fixed_temperature=model.log_temperature.detach().clone()
        order_gen=torch.Generator(device=device).manual_seed(prior.SEED+29);episode_gen=torch.Generator(device=device).manual_seed(prior.SEED+6731);logs=[]
        for epoch in range(33):
            sums={};norm_sum=0.;clip_count=0;steps=0;movement=0.;lr=.001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
            for group,rate in zip(opt.param_groups,(1.,setting['matrix_rate'],setting['temperature_rate'])):group['lr']=lr*rate
            if epoch:
                model.train();model.teacher.eval();order=torch.randperm(len(keys),generator=order_gen,device=device)
                for start in range(0,len(order),128):
                    idx=order[start:start+128];hidden=episode.hide(idx,episode_gen)
                    loss,parts=terms(model,fit,keys,idx,v,epoch,episode,hidden)
                    opt.zero_grad(set_to_none=True);loss.backward();assert all(p.grad is None for p in model.teacher.parameters())
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    norm_sum+=float(norm);clip_count+=int(float(norm)>5);steps+=1
                    before=model.matrix.detach().clone();opt.step();movement+=float((model.matrix.detach()-before).norm())
                    for k,z in parts.items():sums[k]=sums.get(k,0.)+len(idx)*float(z.detach())
            row=dict(epoch=epoch,lr=lr,matrix_lr=lr*setting['matrix_rate'],temperature_lr=lr*setting['temperature_rate'],
                alignment_weight=1.,reconstruction_weight=.1,minibatch={k:z/len(keys) for k,z in sums.items()},
                full_fit=full_losses(model,fit,keys,v,epoch),gradient_probe=exp.gradient_probe(model,fit,keys,probe,'combined',episode,epoch),
                metric=metric_diagnostic(model,fit,keys,probe,v,episode),mean_preclip_global_gradient_norm=norm_sum/max(1,steps),clipped_minibatch_fraction=clip_count/max(1,steps),mean_effective_matrix_update_frobenius=movement/max(1,steps))
            logs.append(row)
            if epoch in exp.SAVE_EPOCHS:
                assert cross.equal_state(cpu(model.teacher.state_dict()),states[t]);exp.save(out,model,opt,data,arm,config,epoch,rows,records,logs)
            history.append(dict(arm=arm,**row));write(out/'logs'/(arm+'.json'),dict(arm=arm,config=config,epochs=logs))
            if epoch in exp.SAVE_EPOCHS:write(out/'progress.json',dict(rows=rows))
        emit('ARM_COMPLETE',dict(arm=arm,seconds=time.monotonic()-started,hold=rows[-1]['hold_PD'],tune=rows[-1]['tune_PD'],metric=logs[-1]['metric']))
        if v=='matrix_lr003':
            for row in (r for r in rows if r['arm']==arm):
                old=next(z for z in reference if all(z[k]==row[k] for k in ('teacher_seed','student_seed','student_epoch')))
                score=max(abs(row[k]-old[k]) for k in ('hold_PD','tune_PD','temperature'));loss=abs(row['fit_reference_loss']-old['fit_reference_loss'])
                assert score<1e-7 and loss<1e-6,(row['config'],score,loss)
                anchors.append(dict(config=row['config'],score_error=score,reference_loss_error=loss))
        del model,opt
    write(out/'anchor_verification.json',dict(verified=True,max_score_error=max(x['score_error'] for x in anchors),max_reference_loss_error=max(x['reference_loss_error'] for x in anchors),rows=anchors,
        historical_score_reference_available=True,scope='Locked slower-matrix control reproduced; historical scores used only after training to check parity'))
    write(out/'results.json',dict(rows=rows,primary=engine.summary(rows,32),secondary=engine.summary(rows,16),no_old_predictor_supervision=True,HOLD_used_for_checkpoint_selection=False))
    for name in CODE:
        path=out/'code'/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,path)
    write(out/'model_manifest.json',dict(checkpoints=records,files_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}));emit('COMPLETE',engine.summary(rows,32)['summary'])


def verify(out):
    # Reuse the exact predictor/readout replay, supplying this screen's factories
    # and actual loss. Shared evaluation always retains the common reference loss.
    from rico.experiments import direct_mil_graph_trust_groups as replay
    exp.RIDGE=.01;replay.make_model=make_model;replay.full_losses=full_losses
    replay.verify_impl(out)
    device=torch.device('cuda');data=core.load_saved(out,device);fit=data[0];episode=exp.EpisodeGraph(fit,data[1],out,load=True)
    probe=torch.tensor(json.loads((out/'gradient_probe.json').read_text())['indices'],device=device)
    manifest=json.loads((out/'model_manifest.json').read_text());errors=[]
    def compare(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:compare(a[k],b[k])
        elif isinstance(a,list):
            assert len(a)==len(b)
            for x,y in zip(a,b):compare(x,y)
        elif a is None:assert b is None
        else:errors.append(abs(float(a)-float(b)))
    for rec in manifest['checkpoints']:
        payload=torch.load(out/rec['path'],map_location=device,weights_only=True);config=payload['config'];model=make_model(device,**config);model.load_state_dict(payload['state_dict']);model.teacher.requires_grad_(False);model.eval()
        with torch.no_grad():keys,_=core.teacher_outputs(model,fit)
        arm=rec['config'].rsplit('_student',1)[0];log=json.loads((out/'logs'/(arm+'.json')).read_text())['epochs'][payload['student_epoch']]
        compare(metric_diagnostic(model,fit,keys,probe,config['variant'],episode),log['metric'])
    assert max(errors)<1e-6,max(errors)
    result=json.loads((out/'runner_verification.json').read_text());result.update(metric_diagnostics_verified=True,metric_diagnostic_max_error=max(errors));result['max_error']=max(result['max_error'],max(errors));write(out/'runner_verification.json',result)
    emit('METRIC_DIAGNOSTICS_VERIFIED',dict(models=len(manifest['checkpoints']),max_error=max(errors)))


def main():
    global TEACHERS,SETTINGS
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','verify'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--confirm-ranks',choices=('8','16','8,16'));a=p.parse_args()
    if a.confirm_ranks:
        TEACHERS=(123462,);keep=['matrix_lr003']+['lowrank'+r for r in a.confirm_ranks.split(',')]
        SETTINGS={name:SETTINGS[name] for name in keep}
    if a.command=='run':run(a.out,confirm=bool(a.confirm_ranks))
    else:verify(a.out)

if __name__=='__main__':main()
