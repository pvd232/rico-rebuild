"""Matched fresh metric penalty, matrix rate, and temperature-rate screen.

All nine settings use fixed cell bags, full fading anchors, random donor
withholding and the calibrated training-only reconstruction readout.
"""
from __future__ import annotations
import argparse, json, math, shutil, socket, time, os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments import direct_mil_varpro_episodic as exp

engine,core,prior,cross,base,fade=exp.engine,exp.core,exp.prior,exp.cross,exp.base,exp.fade
write,emit,sha,cpu=exp.write,exp.emit,exp.sha,exp.cpu
TEACHERS=exp.TEACHERS; STUDENTS=exp.STUDENTS
SETTINGS={
    'reference':dict(penalty=.1,matrix_rate=.1,temperature_rate=.1),
    'penalty0':dict(penalty=0.,matrix_rate=.1,temperature_rate=.1),
    'penalty001':dict(penalty=.01,matrix_rate=.1,temperature_rate=.1),
    'penalty003':dict(penalty=.03,matrix_rate=.1,temperature_rate=.1),
    'penalty03':dict(penalty=.3,matrix_rate=.1,temperature_rate=.1),
    'matrix_lr003':dict(penalty=.1,matrix_rate=.03,temperature_rate=.1),
    'matrix_lr03':dict(penalty=.1,matrix_rate=.3,temperature_rate=.1),
    'temperature_fixed':dict(penalty=.1,matrix_rate=.1,temperature_rate=0.),
    'temperature_slow':dict(penalty=.1,matrix_rate=.1,temperature_rate=.01),
}
CODE=['src/rico/experiments/direct_mil_metric_tuning.py',
      'src/rico/experiments/direct_mil_graph_trust_groups.py',
      '.github/workflows/direct-mil-metric-tuning.yml',
      'reports/direct_mil_metric_tuning_protocol_2026-09-28.md',
      'reports/direct_mil_metric_tuning_review_2026-09-28.md']


def make_model(device,variant,teacher_seed,student_seed,anchor_dims=128):
    assert variant in SETTINGS
    return exp.make_model(device,'combined',teacher_seed,student_seed,anchor_dims)


def optimizer(model,variant,lr=.001):
    s=SETTINGS[variant]
    # Keep temperature differentiable even at LR0: the global clipping norm and
    # its diagnostic gradient remain comparable. AdamW weight decay is zero.
    return torch.optim.AdamW([
        dict(params=list(model.student.parameters())+list(model.auxiliary.parameters()),lr=lr,weight_decay=.0001),
        dict(params=[model.matrix],lr=lr*s['matrix_rate'],weight_decay=0.),
        dict(params=[model.log_temperature],lr=lr*s['temperature_rate'],weight_decay=0.)],fused=True)


def terms(model,fit,keys,idx,variant,epoch,episode=None,hidden=None):
    q=exp.student_query(model,fit,idx,episode,hidden)
    pred,_=exp.retrieve(model,fit,keys,q,idx,hidden)
    c=fit['memory'];coefficient=F.mse_loss(pred,c[idx]);raw_corr=1-base.rowcorr_t(pred,c[idx]).mean()
    raw_align=1-F.cosine_similarity(q,keys[idx],dim=1).mean()
    geometry=SETTINGS[variant]['penalty']*model.proximity()
    total=sum((coefficient,.2*raw_corr,raw_align,geometry))
    mse,penalty,_,_=exp.varpro(model,fit);total=total+exp.RECONSTRUCTION_WEIGHT*(mse+penalty)
    parts=dict(retrieval_coefficient=coefficient,retrieval_correlation_raw=raw_corr,retrieval_correlation_weighted=.2*raw_corr,
        alignment_raw=raw_align,alignment_weighted=raw_align,reconstruction_raw=mse,reconstruction_weighted=exp.RECONSTRUCTION_WEIGHT*mse,
        decoder_ridge_raw=penalty,decoder_ridge_weighted=exp.RECONSTRUCTION_WEIGHT*penalty,metric_regularization=geometry,total=total)
    return total,parts


@torch.no_grad()
def full_losses(model,fit,keys,variant,epoch):
    model.eval();idx=torch.arange(len(keys),device=keys.device)
    return {k:float(v) for k,v in terms(model,fit,keys,idx,variant,epoch)[1].items()}


def metric_diagnostic(model,fit,keys,idx,variant,episode):
    """Actual masked retrieval gradients on W; fixed probe never mutates .grad."""
    model.eval();hidden=episode.hide(idx,torch.Generator(device=idx.device).manual_seed(prior.SEED+7441))
    # Student output is detached: W derivatives are unchanged, while the probe
    # cannot inadvertently backpropagate through or update the student.
    with torch.no_grad():q=exp.student_query(model,fit,idx,episode,hidden)
    pred,weights=exp.retrieve(model,fit,keys,q,idx,hidden)
    objectives=dict(coefficient=F.mse_loss(pred,fit['memory'][idx]),
        correlation=.2*(1-base.rowcorr_t(pred,fit['memory'][idx]).mean()),
        geometry=model.proximity())
    grads={}
    for name,value in objectives.items():
        gg=torch.autograd.grad(value,(model.matrix,model.log_temperature),retain_graph=True,allow_unused=True)
        grads[name]=[torch.zeros_like(p) if g is None else g for p,g in zip((model.matrix,model.log_temperature),gg)]
    response=grads['coefficient'][0]+grads['correlation'][0]
    raw=grads['geometry'][0];weighted=SETTINGS[variant]['penalty']*raw
    norm=response.norm()*weighted.norm()
    cosine=float((response*weighted).sum()/norm) if float(norm)>1e-20 else None
    with torch.no_grad():
        w=model.matrix.double().cpu();gram=w.T@w;singular=torch.linalg.svdvals(w)
        eigen=singular.square();mass=eigen/eigen.sum()
        family=float(gram[128:,128:].trace()/64);response_scale=float(gram[:128,:128].trace()/128)
        def concentration(p):
            entropy=-(p*p.clamp_min(1e-30).log()).sum(1)
            return dict(entropy_mean=float(entropy.mean()),effective_donors_mean=float(entropy.exp().mean()),
                inverse_simpson_mean=float((1/p.square().sum(1)).mean()),top1_mass_mean=float(p.max(1).values.mean()),
                top10_mass_mean=float(p.topk(10,dim=1).values.sum(1).mean()))
        q_all=model.query(fit['features'],fit['graph']);all_idx=torch.arange(len(keys),device=keys.device)
        _,full=exp.retrieve(model,fit,keys,q_all,all_idx)
        return dict(penalty_weight=SETTINGS[variant]['penalty'],temperature=float(model.log_temperature.exp()),
            geometry_raw=float(objectives['geometry']),geometry_weighted=float(objectives['geometry'])*SETTINGS[variant]['penalty'],
            matrix_gradient=dict(coefficient_norm=float(grads['coefficient'][0].norm()),correlation_weighted_norm=float(grads['correlation'][0].norm()),
                response_norm=float(response.norm()),geometry_raw_norm=float(raw.norm()),geometry_weighted_norm=float(weighted.norm()),
                geometry_to_response_norm_ratio=float(weighted.norm()/response.norm().clamp_min(1e-30)),
                response_geometry_cosine=cosine,combined_norm=float((response+weighted).norm())),
            log_temperature_response_gradient=float(grads['coefficient'][1]+grads['correlation'][1]),
            singular_values=singular.tolist(),singular_min=float(singular[-1]),singular_max=float(singular[0]),
            condition_number=float(singular[0]/singular[-1].clamp_min(1e-30)),effective_gram_rank=float((-(mass*mass.log()).sum()).exp()),
            response_block_mean_eigen_energy=response_scale,family_block_mean_eigen_energy=family,family_response_energy_ratio=family/response_scale,
            cross_block_frobenius=float(gram[:128,128:].norm()),full_fit_donors=concentration(full),masked_probe_donors=concentration(weights),
            hidden_donor_weight_max=float(weights[:,hidden].abs().max()))


def preflight(fit,context,episode,device):
    checks=exp.preflight(fit,context,episode,device)
    a=make_model(device,'reference',TEACHERS[0],STUDENTS[0]);b=make_model(device,'reference',TEACHERS[0],STUDENTS[0])
    a.teacher.requires_grad_(False);b.teacher.requires_grad_(False);a.eval();b.eval()
    with torch.no_grad():keys,_=core.teacher_outputs(a,fit)
    idx=torch.arange(128,device=device);hidden=episode.hide(idx,torch.Generator(device=device).manual_seed(8317))
    old,_=exp.terms(a,fit,keys,idx,'combined',1,episode,hidden);new,_=terms(b,fit,keys,idx,'reference',1,episode,hidden)
    torch.testing.assert_close(old,new,atol=0,rtol=0)
    scorer=[p for n,p in a.named_parameters() if not n.startswith(('teacher.','student.','auxiliary.'))]
    oa=torch.optim.AdamW([dict(params=list(a.student.parameters())+list(a.auxiliary.parameters()),lr=.001,weight_decay=.0001),dict(params=scorer,lr=.0001,weight_decay=0.)],fused=True)
    ob=optimizer(b,'reference')
    old.backward();new.backward()
    for model in (a,b):torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
    oa.step();ob.step();error=max(float((v-b.state_dict()[k]).abs().max()) for k,v in a.state_dict().items())
    assert error==0,error
    init=make_model(device,'reference',TEACHERS[0],STUDENTS[0]).state_dict()
    changes={}
    for variant in SETTINGS:
        m=make_model(device,variant,TEACHERS[0],STUDENTS[0]);assert cross.equal_state(m.state_dict(),init)
        m.teacher.requires_grad_(False);m.eval();opt=optimizer(m,variant);before=m.log_temperature.detach().clone()
        loss,_=terms(m,fit,keys,idx,variant,1,episode,hidden);loss.backward()
        assert m.matrix.grad is not None and float(m.matrix.grad.norm())>0 and m.log_temperature.grad is not None
        assert all(p.grad is None for p in m.teacher.parameters())
        torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);opt.step()
        delta=float(m.log_temperature-before);changes[variant]=delta
        assert (delta==0) if variant=='temperature_fixed' else (delta!=0)
        before_grads={n:p.grad.clone() if p.grad is not None else None for n,p in m.named_parameters()}
        diag=metric_diagnostic(m,fit,keys,idx,variant,episode)
        for n,p in m.named_parameters():
            assert (p.grad is None) if before_grads[n] is None else torch.equal(p.grad,before_grads[n]),n
        assert diag['hidden_donor_weight_max']==0 and math.isfinite(diag['matrix_gradient']['combined_norm'])
    # At W=I geometry gradient is necessarily zero. Check the implemented
    # derivative after moving W, rather than treating its initial zero as a bug.
    w=b.matrix;value=b.proximity();actual,=torch.autograd.grad(value,w)
    expected=4*w@(w.T@w-b.identity_matrix)/192
    gerr=float((actual-expected).abs().max());assert gerr<1e-6
    checks.update(split_optimizer_one_step_state_error=error,reference_loss_error=float((old-new).abs()),
        all_variant_initializations_identical=True,temperature_one_step_changes=changes,
        gram_gradient_analytic_max_error=gerr,diagnostics_leave_parameter_gradients_unchanged=True,
        fixed_temperature_uses_zero_lr_with_global_clip_parity=True)
    return checks


def advance_streams(fit,episode,order_gen,episode_gen,epochs):
    for _ in range(epochs):
        order=torch.randperm(len(fit['memory']),generator=order_gen,device=fit['memory'].device)
        for start in range(0,len(order),128):episode.hide(order[start:start+128],episode_gen)


def recovery_parity(out,fit,episode,device):
    """Reproduce a completed reference's epochs25-32 from its saved epoch24."""
    arm='reference_t123460_s123460'
    payload=torch.load(out/'checkpoints'/(arm+'_student24.pt'),map_location=device,weights_only=True)
    model=make_model(device,**payload['config']);model.load_state_dict(payload['state_dict']);model.teacher.requires_grad_(False);model.eval()
    with torch.no_grad():keys,_=core.teacher_outputs(model,fit)
    opt=optimizer(model,'reference');opt.load_state_dict(payload['optimizer'])
    order_gen=torch.Generator(device=device).manual_seed(prior.SEED+29);episode_gen=torch.Generator(device=device).manual_seed(prior.SEED+6731)
    advance_streams(fit,episode,order_gen,episode_gen,24)
    for epoch in range(25,33):
        model.train();model.teacher.eval()
        for group,rate in zip(opt.param_groups,(1.,.1,.1)):group['lr']=.0001*rate
        order=torch.randperm(len(keys),generator=order_gen,device=device)
        for start in range(0,len(order),128):
            idx=order[start:start+128];hidden=episode.hide(idx,episode_gen)
            loss,_=terms(model,fit,keys,idx,'reference',epoch,episode,hidden)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
    expected=torch.load(out/'checkpoints'/(arm+'_student32.pt'),map_location=device,weights_only=True)
    assert cross.equal_state(model.state_dict(),expected['state_dict'])
    actual_opt=opt.state_dict()
    for key,state in expected['optimizer']['state'].items():
        for name,value in state.items():
            actual=actual_opt['state'][key][name]
            assert torch.equal(actual,value) if torch.is_tensor(value) else actual==value
    return dict(reference='reference_t123460_s123460_student24_to32',replayed_epochs=8,model_state_max_error=0.,optimizer_state_max_error=0.)


def run(out,resume=False,historical_reference=True):
    exp.RIDGE=.01
    if not historical_reference:
        assert not resume and all(t not in exp.TEACHERS for t in TEACHERS)
    if not resume:
        out.mkdir(parents=True,exist_ok=False)
        for n in ('teachers','checkpoints','predictions','logs','readouts'):(out/n).mkdir()
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    if resume:
        assert not (out/'results.json').exists(),'Use verify for a completed run'
        old_protocol=json.loads((out/'protocol.json').read_text());assert old_protocol['settings']==SETTINGS
        data=core.load_saved(out,device)
    else:data=prior.load_inputs(out,device)
    fit,context=data[:2];episode=exp.EpisodeGraph(fit,context,out,load=resume)
    coordinates,target=fade.response_targets(fit,None if resume else out)
    if resume:
        checks=json.loads((out/'preflight.json').read_text());checks['recovery_parity']=recovery_parity(out,fit,episode,device)
    else:checks=preflight(fit,context,episode,device)
    write(out/'preflight.json',checks);emit('PREFLIGHT',checks)
    arms={f'{v}_t{t}_s{s}':dict(variant=v,teacher_seed=t,student_seed=s,anchor_dims=128) for v in SETTINGS for t in TEACHERS for s in STUDENTS}
    write(out/'protocol.json',dict(arms=arms,settings=SETTINGS,teacher_epochs=15,student_epochs=32,primary_endpoint=32,secondary_endpoint=16,
        teacher_anchor='Full128, weight1 through5, linear to.1 at15; fixed cell bags; teacher frozen during student training',
        student_alignment_weight=1.,reconstruction=dict(ridge=.01,weight=.1,scope='Exact affine full-FIT decoder, ordinary graph; training only'),
        donor_withholding=.2,metric='Shared full192x192, identity initialization, same live matrix on queries and donors',
        initial_temperature=.115,student_lr='1e-3 through8,3e-4 through16,1e-4 through32',rates_relative_to_student=True,
        fixed_temperature='Zero learning rate, zero weight decay; gradient retained in global norm for matched clipping',
        diagnostics='Every epoch: raw/weighted losses, student and W gradient probes, singular spectrum, block energies, donor entropy/concentration',
        confirmation_gate='Mean HOLD gain>=.0002, >=3/4 paired wins, worst HOLD decline<=.0001 before third-teacher confirmation',
        training_splits=['fit'],old_predictor_supervision=False,ensembles=False,joint_updates=0,
        HOLD_used_for_development=True,HOLD_used_for_checkpoint_selection=False,
        host=socket.gethostname(),torch=torch.__version__,gpu=torch.cuda.get_device_name()))
    states={}
    for t in TEACHERS:
        if resume:states[t]=torch.load(out/'teachers'/'d128'/str(t)/'epoch15.pt',map_location='cpu',weights_only=True)['state_dict']
        else:
            model=make_model(device,'reference',t,STUDENTS[0]);states[t]=engine.train_teacher(model,fit,target,coordinates,out/'teachers'/'d128'/str(t),t,128);del model
    probe=torch.randperm(len(fit['memory']),generator=torch.Generator().manual_seed(prior.SEED+8701))[:128].to(device)
    write(out/'gradient_probe.json',dict(indices=probe.cpu().tolist(),scope='Fixed FIT128 and fixed hidden donors; shared-student and metric-W gradients; no optimizer updates',teacher_frozen=True))
    rows,records,history=[],[],[]
    if resume:
        recovery=json.loads((out/'recovery_provenance.json').read_text())
        for name,digest in recovery['preserved_files_sha256'].items():assert sha(out/name)==digest,name
        rows=json.loads((out/'progress.json').read_text())['rows']
        for row in rows:
            path='checkpoints/'+row['config']+'.pt';records.append(dict(config=row['config'],path=path,sha256=sha(out/path)))
        recovery.update(resumed_source=os.environ.get('GITHUB_SHA'),resumed_github_run=os.environ.get('GITHUB_RUN_ID'),parity=checks['recovery_parity'])
        write(out/'recovery_provenance.json',recovery)
    for arm,config in arms.items():
        v,t,s=(config[k] for k in ('variant','teacher_seed','student_seed'));setting=SETTINGS[v];started=time.monotonic()
        completed=[r['student_epoch'] for r in rows if r['arm']==arm]
        if 32 in completed:
            emit('PRESERVED_ARM',dict(arm=arm,checkpoints=len(completed)));continue
        model=make_model(device,**config);initial=out/('initial_'+arm+'.pt')
        if initial.exists():assert cross.equal_state(cpu(model.state_dict()),torch.load(initial,map_location='cpu',weights_only=True))
        else:torch.save(cpu(model.state_dict()),initial)
        model.teacher.load_state_dict(states[t]);model.teacher.requires_grad_(False);model.eval()
        with torch.no_grad():keys,_=core.teacher_outputs(model,fit)
        opt=optimizer(model,v);fixed_temperature=model.log_temperature.detach().clone()
        order_gen=torch.Generator(device=device).manual_seed(prior.SEED+29);episode_gen=torch.Generator(device=device).manual_seed(prior.SEED+6731);logs=[]
        first_epoch=0
        if completed:
            last=max(completed);payload=torch.load(out/'checkpoints'/(arm+f'_student{last}.pt'),map_location=device,weights_only=True)
            model.load_state_dict(payload['state_dict']);opt.load_state_dict(payload['optimizer'])
            logs=json.loads((out/'logs'/(arm+'.json')).read_text())['epochs'][:last+1]
            advance_streams(fit,episode,order_gen,episode_gen,last);first_epoch=last+1
            emit('RESUME_ARM',dict(arm=arm,saved_epoch=last,next_epoch=first_epoch))
        for epoch in range(first_epoch,33):
            sums={};norm_sum=0.;clip_count=0;steps=0;lr=.001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
            for group,rate in zip(opt.param_groups,(1.,setting['matrix_rate'],setting['temperature_rate'])):group['lr']=lr*rate
            if epoch:
                model.train();model.teacher.eval();order=torch.randperm(len(keys),generator=order_gen,device=device)
                for start in range(0,len(order),128):
                    idx=order[start:start+128];hidden=episode.hide(idx,episode_gen)
                    loss,parts=terms(model,fit,keys,idx,v,epoch,episode,hidden)
                    opt.zero_grad(set_to_none=True);loss.backward();assert all(p.grad is None for p in model.teacher.parameters())
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    norm_sum+=float(norm);clip_count+=int(float(norm)>5);steps+=1;opt.step()
                    for k,z in parts.items():sums[k]=sums.get(k,0.)+len(idx)*float(z.detach())
            if v=='temperature_fixed':assert torch.equal(model.log_temperature.detach(),fixed_temperature)
            row=dict(epoch=epoch,lr=lr,matrix_lr=lr*setting['matrix_rate'],temperature_lr=lr*setting['temperature_rate'],
                alignment_weight=1.,reconstruction_weight=.1,minibatch={k:z/len(keys) for k,z in sums.items()},
                full_fit=full_losses(model,fit,keys,v,epoch),gradient_probe=exp.gradient_probe(model,fit,keys,probe,'combined',episode,epoch),
                metric=metric_diagnostic(model,fit,keys,probe,v,episode),mean_preclip_global_gradient_norm=norm_sum/max(1,steps),clipped_minibatch_fraction=clip_count/max(1,steps))
            logs.append(row)
            if epoch in exp.SAVE_EPOCHS:
                assert cross.equal_state(cpu(model.teacher.state_dict()),states[t]);exp.save(out,model,opt,data,arm,config,epoch,rows,records,logs)
            history.append(dict(arm=arm,**row));write(out/'logs'/(arm+'.json'),dict(arm=arm,config=config,epochs=logs))
            if epoch in exp.SAVE_EPOCHS:write(out/'progress.json',dict(rows=rows))
        emit('ARM_COMPLETE',dict(arm=arm,seconds=time.monotonic()-started,hold=rows[-1]['hold_PD'],tune=rows[-1]['tune_PD'],metric=logs[-1]['metric']))
        if v=='reference' and historical_reference:
            # Fail early if this runner cannot reproduce the pinned control.
            reference=json.loads(Path('reports/donor_ridge_combined_20260928/results.json').read_text())
            for row in (r for r in rows if r['arm']==arm):
                old=next(z for z in reference['rows'] if all(z[k]==row[k] for k in ('teacher_seed','student_seed','student_epoch')))
                assert max(abs(row[k]-old[k]) for k in ('hold_PD','tune_PD','temperature'))<1e-7,row['config']
        del model,opt
    reference=json.loads(Path('reports/donor_ridge_combined_20260928/results.json').read_text());anchors=[]
    for row in rows:
        if row['variant']!='reference' or not historical_reference:continue
        old=next(z for z in reference['rows'] if all(z[k]==row[k] for k in ('teacher_seed','student_seed','student_epoch')))
        score=max(abs(row[k]-old[k]) for k in ('hold_PD','tune_PD','temperature'));loss=abs(row['fit_reference_loss']-old['fit_reference_loss'])
        assert score<1e-7 and loss<1e-6,(row['config'],score,loss);anchors.append(dict(config=row['config'],score_error=score,reference_loss_error=loss))
    write(out/'anchor_verification.json',dict(verified=True,max_score_error=max([x['score_error'] for x in anchors]+[0.]),max_reference_loss_error=max([x['reference_loss_error'] for x in anchors]+[0.]),rows=anchors,
        historical_score_reference_available=historical_reference,scope='Historical combined reference reproduction' if historical_reference else 'Fresh within-run third-teacher comparison; no historical combined score exists for this teacher'))
    write(out/'results.json',dict(rows=rows,primary=engine.summary(rows,32),secondary=engine.summary(rows,16),no_old_predictor_supervision=True,HOLD_used_for_checkpoint_selection=False))
    for name in CODE:
        path=out/'code'/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,path)
    if resume:
        for name,digest in recovery['preserved_files_sha256'].items():assert sha(out/name)==digest,name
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
        if config['variant']=='temperature_fixed':assert abs(float(model.log_temperature.exp())-.115)<1e-7
    assert max(errors)<1e-6,max(errors)
    result=json.loads((out/'runner_verification.json').read_text());result.update(metric_diagnostics_verified=True,metric_diagnostic_max_error=max(errors));result['max_error']=max(result['max_error'],max(errors));write(out/'runner_verification.json',result)
    emit('METRIC_DIAGNOSTICS_VERIFIED',dict(models=len(manifest['checkpoints']),max_error=max(errors)))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','verify'));p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.command=='run':run(a.out,a.resume)
    else:verify(a.out)

if __name__=='__main__':main()
