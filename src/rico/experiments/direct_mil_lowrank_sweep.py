"""Low-rank student-rate, metric-rate and duration sweep with seed confirmation."""
from __future__ import annotations
import argparse,json,math,os,shutil,socket,time
from pathlib import Path
import numpy as np
import torch
from rico.experiments import direct_mil_metric_lowrank as low

exp,screen=low.exp,low.screen
engine,core,prior,cross,base,fade=exp.engine,exp.core,exp.prior,exp.cross,exp.base,exp.fade
write,emit,sha,cpu=exp.write,exp.emit,exp.sha,exp.cpu
EPOCHS=(0,16,32,48,64)
SETTINGS={}
for rank in (0,8,16):
    for stag,scale in [('05',.5),('1',1.),('2',2.)]:
        for mtag,rate in [('003',.03),('01',.1),('03',.3)]:
            if rank==0 and rate!=.03:continue
            name=f'r{rank}_s{stag}_m{mtag}'
            SETTINGS[name]=dict(rank=rank,student_scale=scale,matrix_rate=rate,penalty=.1,temperature_rate=.1)
BASELINE='r0_s1_m003'
screen.SETTINGS.update(SETTINGS)
CODE=low.CODE+['src/rico/experiments/direct_mil_lowrank_sweep.py',
    'tools/publish_lowrank_sweep.py','.github/workflows/direct-mil-lowrank-sweep.yml',
    'reports/direct_mil_lowrank_sweep_protocol_2026-09-28.md',
    'reports/direct_mil_lowrank_sweep_review_2026-09-28.md',
    'configs/frozen_direct_mil_fresh_metric_rate003_2026-09-28.json']


def alias(variant):
    rank=SETTINGS[variant]['rank']
    return 'lowrank'+str(rank) if rank else 'matrix_lr003'


def make_model(device,variant,teacher_seed,student_seed,anchor_dims=128):
    return low.make_model(device,alias(variant),teacher_seed,student_seed,anchor_dims)


def scheduled_rates(variant,epoch):
    c=SETTINGS[variant];base_lr=.001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
    student=base_lr*c['student_scale']
    # Temperature retains the baseline clock, independently of student scaling.
    return student,student*c['matrix_rate'],base_lr*.1


def optimizer(model,variant):
    a,b,c=scheduled_rates(variant,0)
    return torch.optim.AdamW([
        dict(params=list(model.student.parameters())+list(model.auxiliary.parameters()),lr=a,weight_decay=.0001),
        dict(params=low.metric_parameters(model),lr=b,weight_decay=0.),
        dict(params=[model.log_temperature],lr=c,weight_decay=0.)],fused=True)


terms=low.terms
full_losses=low.full_losses


def metric_diagnostic(model,fit,keys,idx,variant,episode):
    return low.metric_diagnostic(model,fit,keys,idx,alias(variant),episode)


def preflight(fit,context,episode,device):
    checks=low.preflight(fit,context,episode,device)
    a=make_model(device,BASELINE,123460,123460);b=make_model(device,BASELINE,123460,123460)
    a.teacher.requires_grad_(False);b.teacher.requires_grad_(False);a.eval();b.eval()
    with torch.no_grad():keys,_=core.teacher_outputs(a,fit)
    idx=torch.arange(128,device=device);hidden=episode.hide(idx,torch.Generator(device=device).manual_seed(8317))
    oa=low.optimizer(a,'matrix_lr003');ob=optimizer(b,BASELINE)
    x,_=low.terms(a,fit,keys,idx,'matrix_lr003',1,episode,hidden);y,_=terms(b,fit,keys,idx,BASELINE,1,episode,hidden)
    torch.testing.assert_close(x,y,atol=0,rtol=0)
    x.backward();y.backward()
    for m in (a,b):torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True)
    oa.step();ob.step();assert cross.equal_state(a.state_dict(),b.state_dict())
    for v in SETTINGS:
        for e in (1,8,9,16,17,32,48,64):
            rates=scheduled_rates(v,e);assert all(z>0 for z in rates)
            assert rates[2]==scheduled_rates(BASELINE,e)[2]
    checks.update(sweep_baseline_one_step_exact=True,temperature_schedule_independent_of_student_scale=True,
        starting_rates={v:scheduled_rates(v,1) for v in SETTINGS})
    return checks


def summary(rows,epoch):
    chosen=[r for r in rows if r['student_epoch']==epoch];result={}
    for variant in sorted({r['variant'] for r in chosen}):
        rr=[r for r in chosen if r['variant']==variant]
        result[variant]=dict(n=len(rr),mean_HOLD=float(np.mean([r['hold_PD'] for r in rr])),
            mean_TUNE=float(np.mean([r['tune_PD'] for r in rr])),worst_HOLD=min(r['hold_PD'] for r in rr))
    return dict(student_epoch=epoch,rows=chosen,summary=result)


def plan(phase,selection_path):
    if phase=='screen':
        return {v:64 for v in SETTINGS},[(123460,123460)],None
    selection=json.loads(selection_path.read_text())
    assert selection['screen_verified'] and len(selection['lowrank_finalists'])==2
    assert {SETTINGS[x['variant']]['rank'] for x in selection['lowrank_finalists']}=={8,16}
    limits={BASELINE:32}
    for x in selection['lowrank_finalists']+[selection['full_matrix_finalist']]:
        assert x['student_epoch'] in EPOCHS[1:]
        limits[x['variant']]=max(limits.get(x['variant'],32),x['student_epoch'])
    pairs=[(t,s) for t in (123460,123461,123462) for s in (123460,123461) if (t,s)!=(123460,123460)]
    return limits,pairs,selection


def parity_reference(variant,t,s,epoch):
    c=SETTINGS[variant]
    if epoch not in (0,16,32) or c['student_scale']!=1 or c['matrix_rate']!=.03:return None
    if c['rank']==0:
        return next((r for r in low.reference_rows() if all(r[k]==z for k,z in [('teacher_seed',t),('student_seed',s),('student_epoch',epoch)])),None)
    rows=json.loads(Path('reports/metric_lowrank_20260928/results.json').read_text())['rows']
    return next((r for r in rows if all(r[k]==z for k,z in [('variant',alias(variant)),('teacher_seed',t),('student_seed',s),('student_epoch',epoch)])),None)


def run(out,phase,selection_path):
    exp.RIDGE=.01;limits,pairs,selection=plan(phase,selection_path)
    out.mkdir(parents=True,exist_ok=False)
    for name in ('teachers','checkpoints','predictions','logs','readouts'):(out/name).mkdir()
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    data=prior.load_inputs(out,device);fit,context=data[:2];episode=exp.EpisodeGraph(fit,context,out)
    coordinates,target=fade.response_targets(fit,out)
    checks=preflight(fit,context,episode,device);write(out/'preflight.json',checks);emit('PREFLIGHT',checks)
    arms={f'{v}_t{t}_s{s}':dict(variant=v,teacher_seed=t,student_seed=s,anchor_dims=128) for v in limits for t,s in pairs}
    saved={arm:[e for e in EPOCHS if e<=limits[c['variant']]] for arm,c in arms.items()}
    protocol=dict(phase=phase,arms=arms,settings=SETTINGS,limits=limits,save_epochs=saved,expected_saved_checkpoints=sum(map(len,saved.values())),
        teacher_epochs=15,student_endpoints=list(EPOCHS[1:]),selection=selection,
        teacher_anchor='Full128 weight1 through5, linear fade to.1 at15; fixed bags; frozen during student training',
        student_alignment=1.,reconstruction=dict(ridge=.01,weight=.1,training_only=True),donor_withholding=.2,
        student_lr='scale times [1e-3 through8,3e-4 through16,1e-4 thereafter]',
        matrix_lr='ratio times scaled student rate; both factors receive same rate',temperature_lr='[1e-4 through8,3e-5 through16,1e-5 thereafter], independent of student scale',
        penalty='.1*||W^T W-I||_F^2/192 on effective W; no factor penalty or factor decay',
        frozen_baseline='r0_s1_m003 at epoch32',
        finalist_rule='One largest screen HOLD per rank; also best full-matrix setting. Tie: earlier epoch, then lexical variant. Confirm five remaining seed pairs at those fixed endpoints; no reselecting epochs.',
        training_splits=['fit'],old_predictor_supervision=False,ensembles=False,HOLD_used_for_development=True,HOLD_used_for_checkpoint_selection=phase=='screen',
        host=socket.gethostname(),torch=torch.__version__,gpu=torch.cuda.get_device_name())
    write(out/'protocol.json',protocol)
    if selection is not None:write(out/'selection.json',selection)
    states={}
    for t in sorted({t for t,s in pairs}):
        model=make_model(device,BASELINE,t,123460);states[t]=engine.train_teacher(model,fit,target,coordinates,out/'teachers'/'d128'/str(t),t,128);del model
    probe=torch.randperm(len(fit['memory']),generator=torch.Generator().manual_seed(prior.SEED+8701))[:128].to(device)
    write(out/'gradient_probe.json',dict(indices=probe.cpu().tolist(),scope='Fixed maskedFIT128, gradients, geometry and effective movement; no updates',teacher_frozen=True))
    rows,records,anchors=[],[],[]
    # Run the locked control first; fail on a parity error before the broad panel.
    order_arms=sorted(arms,key=lambda a:(arms[a]['variant']!=BASELINE,list(arms).index(a)))
    for arm in order_arms:
        config=arms[arm];v,t,s=(config[k] for k in ('variant','teacher_seed','student_seed'));started=time.monotonic()
        model=make_model(device,**config);torch.save(cpu(model.state_dict()),out/('initial_'+arm+'.pt'))
        model.teacher.load_state_dict(states[t]);model.teacher.requires_grad_(False);model.eval()
        with torch.no_grad():keys,_=core.teacher_outputs(model,fit)
        opt=optimizer(model,v);order_gen=torch.Generator(device=device).manual_seed(prior.SEED+29);episode_gen=torch.Generator(device=device).manual_seed(prior.SEED+6731);logs=[]
        for epoch in range(limits[v]+1):
            rates=scheduled_rates(v,epoch)
            for group,rate in zip(opt.param_groups,rates):group['lr']=rate
            sums={};norm_sum=0.;movement=0.;clip_count=0;steps=0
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
            row=dict(epoch=epoch,lr=rates[0],matrix_lr=rates[1],temperature_lr=rates[2],alignment_weight=1.,reconstruction_weight=.1,
                minibatch={k:z/len(keys) for k,z in sums.items()},full_fit=full_losses(model,fit,keys,v,epoch),
                gradient_probe=exp.gradient_probe(model,fit,keys,probe,'combined',episode,epoch),metric=metric_diagnostic(model,fit,keys,probe,v,episode),
                mean_preclip_global_gradient_norm=norm_sum/max(1,steps),clipped_minibatch_fraction=clip_count/max(1,steps),mean_effective_matrix_update_frobenius=movement/max(1,steps))
            logs.append(row)
            if epoch in saved[arm]:
                assert cross.equal_state(cpu(model.teacher.state_dict()),states[t]);exp.save(out,model,opt,data,arm,config,epoch,rows,records,logs)
                previous=parity_reference(v,t,s,epoch)
                if previous is not None:
                    actual=rows[-1];score=max(abs(actual[k]-previous[k]) for k in ('hold_PD','tune_PD','temperature'));loss_error=abs(actual['fit_reference_loss']-previous['fit_reference_loss'])
                    assert score<1e-7 and loss_error<1e-6,(arm,epoch,score,loss_error)
                    anchors.append(dict(config=actual['config'],score_error=score,reference_loss_error=loss_error))
                write(out/'progress.json',dict(rows=rows))
            write(out/'logs'/(arm+'.json'),dict(arm=arm,config=config,epochs=logs))
        emit('ARM_COMPLETE',dict(arm=arm,seconds=time.monotonic()-started,HOLD=rows[-1]['hold_PD'],TUNE=rows[-1]['tune_PD']));del model,opt
    assert anchors
    write(out/'anchor_verification.json',dict(verified=True,max_score_error=max(x['score_error'] for x in anchors),max_reference_loss_error=max(x['reference_loss_error'] for x in anchors),rows=anchors,scope='Post-training score parity with locked baseline and prior low-rank endpoints; no historical training targets'))
    write(out/'results.json',dict(rows=rows,primary=summary(rows,32),by_epoch={str(e):summary(rows,e) for e in EPOCHS[1:]},no_old_predictor_supervision=True,HOLD_used_for_checkpoint_selection=phase=='screen'))
    for name in CODE+([str(selection_path)] if selection is not None else []):
        path=out/'code'/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,path)
    write(out/'model_manifest.json',dict(checkpoints=records,files_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}));emit('COMPLETE',dict(phase=phase,checkpoints=len(records)))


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
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','verify'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--phase',choices=('screen','confirm'),default='screen')
    p.add_argument('--selection',type=Path,default=Path('reports/metric_lowrank_sweep_20260928/selection.json'))
    a=p.parse_args()
    if a.command=='run':run(a.out,a.phase,a.selection)
    else:verify(a.out)

if __name__=='__main__':main()
