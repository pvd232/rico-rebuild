"""Alternating student updates and exact cached-key teacher gradients, FIT only.

Teacher gradients are accumulated over a student epoch, then replayed through
the cell encoder in batches. This is an alternating optimization experiment,
not a claim of simultaneous full-batch training. Each prediction uses one model.
"""
from __future__ import annotations

import argparse
import gc
import os
import socket
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_expanded_recovery as r

x,c,b,stage,recipe=r.x,r.c,r.b,r.stage,r.recipe
ARMS={'student_continue':None,'teacher_fidelity':0.,'joint_task1':1.,'joint_task3':3.}


def norm(values):
    return float(sum(v.double().square().sum() for v in values).sqrt())


def check_cached_gradient(model,fit):
    params=list(model.parameters());index=torch.arange(8,device='cuda')
    gradient=torch.linspace(-1,1,8*128,device='cuda').reshape(8,128)
    key,_=model(fit['identity'][index],fit['bag'][index],fit['mask'][index])
    direct=torch.autograd.grad((key*gradient).sum(),params,allow_unused=True)
    direct=[torch.zeros_like(p) if g is None else g for p,g in zip(params,direct)]
    cached=[torch.zeros_like(p) for p in params]
    for start in (0,4):
        idx=index[start:start+4]
        key,_=model(fit['identity'][idx],fit['bag'][idx],fit['mask'][idx])
        grads=torch.autograd.grad((key*gradient[start:start+4]).sum(),params,allow_unused=True)
        for i,g in enumerate(grads):
            if g is not None:cached[i]+=g
    delta=[a-b for a,b in zip(direct,cached)]
    relative=norm(delta)/max(norm(direct),1e-12)
    maximum=max(float(v.abs().max()) for v in delta)
    assert relative<1e-4 and maximum<1e-4,(relative,maximum)
    return dict(verified=True,relative_gradient_error=relative,max_absolute_gradient_error=maximum,
        comparison='Direct eight-row teacher gradient vs two four-row cached VJPs; fixed upstream gradient')


def teacher_step(model,opt,fit,bank,original,key_gradient,ratio,scale,epoch):
    model.eval();named=list(model.named_parameters());params=[p for _,p in named]
    task=[torch.zeros_like(p) for p in params];fidelity=[torch.zeros_like(p) for p in params]
    losses={};n=len(bank);cache_error=0.
    for start in range(0,n,128):
        idx=torch.arange(start,min(start+128,n),device='cuda')
        key,z=model(fit['identity'][idx],fit['bag'][idx],fit['mask'][idx])
        # Match the cached no-grad teacher forward before applying its VJP.
        cache_error=max(cache_error,float((key.detach()-bank[idx]).abs().max()))
        torch.testing.assert_close(key.detach(),bank[idx],atol=1e-6,rtol=1e-5)
        mem,mean,std=fit['memory'],fit['mean'],fit['std']
        gene=(z*std+mean)@fit['decoder'].T
        parts=dict(coefficient=(z-(mem[idx]-mean)/std).square().mean(),
            gene=(gene-fit['matched'][idx]).square().mean(),
            gene_correlation=.2*(1-r.row_pd(gene+fit['shift'][idx],fit['global_truth'][idx]).mean()),
            original_key=1-F.cosine_similarity(key,original[idx],dim=1).mean())
        regularizer=sum(parts.values())*len(idx)/n
        surrogate=(key*key_gradient[idx]).sum()
        tg=torch.autograd.grad(surrogate,params,retain_graph=True,allow_unused=True)
        fg=torch.autograd.grad(regularizer,params,allow_unused=True)
        for i,(a,zg) in enumerate(zip(tg,fg)):
            if a is not None:task[i]+=a.detach()
            if zg is not None:fidelity[i]+=zg.detach()
        for k,v in parts.items():losses[k]=losses.get(k,0.)+len(idx)/n*float(v.detach())
    tn,fn=norm(task),norm(fidelity)
    if scale is None:
        assert tn>1e-12 and fn>1e-12,(tn,fn)
        scale=fn/tn
    groups={'teacher_all':list(range(len(named)))}
    for group,markers in {'cell_encoder':('response_encoder',),'biology':('identity_query','gamma'),
                          'attention':('self_attn','attn_v','attn_w','attn_norm'),'head':('coeff_head',)}.items():
        groups[group]=[i for i,(name,_) in enumerate(named) if any(v in name for v in markers)]
    before=[p.detach().clone() for p in params]
    opt.zero_grad(set_to_none=True)
    for p,gt,gf in zip(params,task,fidelity):p.grad=gf+ratio*scale*gt
    clipped=float(torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True));opt.step()
    diag=dict(epoch=epoch,losses=losses,task_gradient_norm=tn,fidelity_gradient_norm=fn,
        task_scale=scale,requested_initial_task_fidelity_ratio=ratio,current_task_fidelity_ratio=ratio*scale*tn/fn,
        task_fidelity_cosine=float(sum((a.double()*v.double()).sum() for a,v in zip(task,fidelity))/(tn*fn)),
        key_gradient_norm=float(key_gradient.norm()),pre_clip_norm=clipped,cached_key_forward_max_error=cache_error,
        relative_gradients=dict(task=b.direct.group_stats(task,named,groups),fidelity=b.direct.group_stats(fidelity,named,groups)),
        updates=b.direct.group_stats([p.detach()-v for p,v in zip(params,before)],named,groups))
    return scale,diag


def source_rows(args):
    assert c.panel.read_json(args.parent/'runner_verification.json')['verified']
    assert c.panel.read_json(args.parent/'cloud_results.ref.json')['all_cloud_files_verified']
    rows=c.panel.read_json(args.parent/'results.json')
    return [row for row in rows if row['arm']==args.source_arm and row['seed'] in args.seeds]


def prepare(args):
    args.out.mkdir(parents=True,exist_ok=True);rows=source_rows(args);assert len(rows)==len(args.seeds)
    refs=c.panel.read_json(args.parent/'input_references.json')['files']
    for path,sha in refs.items():assert c.base.sha(Path(path))==sha,path
    for row in rows:
        folder=args.parent/row['arm']/f"s{row['seed']}";kp=r.keys_path(args.parent,row['configuration'])
        for path,sha in ((folder/'model.pt',row['checkpoint_sha256']),(kp,row['teacher_keys_sha256'])):
            assert c.base.sha(path)==sha;refs[str(path)]=sha
        x.cloud_file(args.parent,str((kp.parent/'teacher.pt').relative_to(args.parent)),refs,'cloud_results.ref.json')
    x.cloud_file(r.CALIBRATED,'shift_100.npz',refs,'cloud_results.ref.json')
    c.write(args.out/'input_references.json',dict(files=refs,source_snapshot=c.panel.read_json(args.parent/'cloud_results.ref.json')['snapshot']))
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        parent=str(args.parent),source_arm=args.source_arm,seeds=args.seeds,arms={a:ARMS[a] for a in args.arms},
        population='Historical treated/current 5-MAD-QC controls',FIT=1703,validation=82,test=272,
        student='Resume saved optimizer, eight alternating epochs plus one frozen-teacher finishing epoch, LR 0.0001 with saved multipliers',
        teacher='One full FIT gradient update per alternating epoch, AdamW LR 0.001; preserve response head fidelity and original keys',
        gradient='Accumulate downstream retrieval dL/dkey across each student epoch; exact encoder VJP at fixed teacher weights; raw alignment target detached',
        calibration='Task/fidelity teacher gradient scale fixed from first FIT update; log norms and cosine each update',
        gradient_cache_reference='https://aclanthology.org/2021.repl4nlp-1.31/',
        ensembles=False,models_per_prediction=1,HOLD_is_untouched=False,production_pointer_changed=False))
    return rows


def run(args):
    source=prepare(args);ctx,fit,bags,episode=x.load(r.SOURCE);r.reliability(bags,fit,args.out)
    fit['shift']=x.tensor(ctx['shifts']['fit']);fit['global_truth']=x.tensor(c.load(r.SOURCE/'truth/fit.npz')['historical'].astype(np.float32))
    shift=c.load(r.CALIBRATED/'shift_100.npz');definitions=r.family_definitions();n=len(fit['memory'])
    probe_idx=torch.randperm(n,device='cuda',generator=torch.Generator(device='cuda').manual_seed(x.SEEDS[0]+8701))[:128]
    results=[]
    for arm in args.arms:
        ratio=ARMS[arm]
        for row in source:
            seed=row['seed'];cfg=row['configuration'].copy();folder=args.out/arm/f's{seed}';folder.mkdir(parents=True)
            assert not cfg.get('reconstruction_frame') and not cfg.get('objective_readout')
            original=x.tensor(c.load(r.keys_path(args.parent,cfg))['keys'])
            teacher=recipe.FilmTeacher(bags,seed=cfg.get('teacher_seed',123460))
            teacher.load_state_dict(torch.load(r.keys_path(args.parent,cfg).parent/'teacher.pt',map_location='cpu',weights_only=True)['state_dict'])
            teacher.eval()
            np.testing.assert_array_equal(recipe.teacher_bank(teacher,fit).detach().cpu().numpy(),original.cpu().numpy())
            if not (args.out/'gradient_cache_parity.json').exists():c.write(args.out/'gradient_cache_parity.json',check_cached_gradient(teacher,fit))
            teacher_opt=torch.optim.AdamW(teacher.parameters(),lr=.001,weight_decay=.0001,fused=True)
            model=r.model_for(seed,cfg,fit)
            saved=torch.load(args.parent/row['arm']/f's{seed}'/'model.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(saved['state_dict']);opt=b.optimizer(model,True);opt.load_state_dict(saved['optimizer'])
            for group in opt.param_groups:group['lr']=.0001*group['multiplier']
            order_gen=torch.Generator(device='cuda').manual_seed(seed+29)
            hide_gen=torch.Generator(device='cuda').manual_seed(seed+7441)
            for _ in range(cfg['epochs']):
                order=torch.randperm(n,device='cuda',generator=order_gen)
                for start in range(0,n,128):
                    ix=order[start:start+128];episode.hide(ix,hide_gen)
                    if cfg.get('family_noise'):torch.randn((len(ix),64),device='cuda')
            bank=original.clone();scale=None;history=[];teacher_diags=[]
            diagnostics=[r.diagnostic(model,ctx,fit,bank,episode,probe_idx,0,cfg)]
            for epoch in range(1,10):
                update_teacher=ratio is not None and epoch<=8
                keys=bank.detach().requires_grad_(update_teacher)
                key_gradient=torch.zeros_like(keys);model.train()
                order=torch.randperm(n,device='cuda',generator=order_gen);sums={}
                for start in range(0,n,128):
                    ix=order[start:start+128];hidden=episode.hide(ix,hide_gen)
                    loss,parts,_,_=r.objective(model,ctx,fit,keys,ix,episode,hidden,cfg)
                    opt.zero_grad(set_to_none=True)
                    if update_teacher:keys.grad=None
                    loss.backward()
                    if update_teacher:key_gradient.add_(keys.grad,alpha=len(ix)/n)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
                    for k,v in parts.items():sums[k]=sums.get(k,0.)+len(ix)*float(v.detach())/n
                if update_teacher:
                    scale,diag=teacher_step(teacher,teacher_opt,fit,bank,original,key_gradient,ratio,scale,epoch)
                    with torch.no_grad():bank=recipe.teacher_bank(teacher,fit)
                    diag['key_cosine_to_original']=float(F.cosine_similarity(bank,original,dim=1).mean())
                    teacher_diags.append(diag);c.write(folder/'teacher_diagnostics.json',teacher_diags)
                history.append(dict(epoch=epoch,student_losses=sums))
                c.write(folder/'history.json',history)
                if epoch in (1,4,8,9):
                    diagnostics.append(r.diagnostic(model,ctx,fit,bank,episode,probe_idx,epoch,cfg))
                    c.write(folder/'diagnostics.json',diagnostics)
                    recipe.emit('JOINT_EPOCH',dict(arm=arm,seed=seed,epoch=epoch,teacher_key_cosine=float(F.cosine_similarity(bank,original,dim=1).mean())))
            cfg.update(teacher_keys_relative=f'{arm}/s{seed}/keys.npz',joint_arm=arm,epochs=cfg['epochs']+9)
            torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),seed=seed,config=cfg),folder/'model.pt')
            torch.save(dict(state_dict=stage.cpu(teacher.state_dict()),seed=cfg.get('teacher_seed',123460)),folder/'teacher.pt')
            c.save(folder/'keys.npz',keys=bank.detach().cpu().numpy())
            with torch.no_grad():pred=recipe.predict(model,ctx,bank)
            for s in x.SPLITS:c.save(folder/f'{s}.npz',**pred[s])
            result=dict(arm=arm,seed=seed,configuration=cfg,checkpoint_sha256=c.base.sha(folder/'model.pt'),teacher_keys_sha256=c.base.sha(folder/'keys.npz'),
                prediction_sha256={s:c.base.sha(folder/f'{s}.npz') for s in x.SPLITS},**r.scores(folder,pred,seed,definitions),
                fixed_policy=dict(response_gain=1.5,shift_ridge=100.,temperature_multiplier=1.,
                    **{s+'_PD':float(c.panel.pearson_delta(np.asarray(1.5*(pred[s]['coefficients']@ctx['decoder'].T)+shift[s],np.float32),
                        c.load(r.SOURCE/'truth'/f'{s}.npz')['historical'])) for s in ('tune','hold')}))
            results.append(result);c.write(args.out/'results.json',results);recipe.emit('JOINT_RESULT',result)
            del model,teacher,opt,teacher_opt,keys,bank,pred;gc.collect();torch.cuda.empty_cache()


def verify(args):
    for path,sha in c.panel.read_json(args.out/'input_references.json')['files'].items():assert c.base.sha(Path(path))==sha,path
    rows=c.panel.read_json(args.out/'results.json');ctx,fit,bags,_=x.load(r.SOURCE)
    shift=c.load(r.CALIBRATED/'shift_100.npz')
    for row in rows:
        cfg=row['configuration'];folder=args.out/row['arm']/f"s{row['seed']}"
        assert c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
        assert c.base.sha(folder/'keys.npz')==row['teacher_keys_sha256']
        teacher=recipe.FilmTeacher(bags);teacher.load_state_dict(torch.load(folder/'teacher.pt',map_location='cpu',weights_only=True)['state_dict']);teacher.eval()
        with torch.no_grad():keys=recipe.teacher_bank(teacher,fit)
        np.testing.assert_array_equal(keys.cpu().numpy(),c.load(folder/'keys.npz')['keys'])
        model=r.model_for(row['seed'],cfg,fit);model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['state_dict'])
        with torch.no_grad():pred=recipe.predict(model,ctx,keys)
        for s in x.SPLITS:
            assert c.base.sha(folder/f'{s}.npz')==row['prediction_sha256'][s]
            for k,v in c.load(folder/f'{s}.npz').items():np.testing.assert_array_equal(pred[s][k],v)
            if s in ('tune','hold'):
                fixed=np.asarray(1.5*(pred[s]['coefficients']@ctx['decoder'].T)+shift[s],np.float32)
                score=float(c.panel.pearson_delta(fixed,c.load(r.SOURCE/'truth'/f'{s}.npz')['historical']))
                assert score==row['fixed_policy'][s+'_PD']
        del model,teacher,keys,pred;gc.collect();torch.cuda.empty_cache()
    aggregate={arm:{s:float(np.mean([v['fixed_policy'][s+'_PD'] for v in rows if v['arm']==arm])) for s in ('tune','hold')} for arm in args.arms}
    c.write(args.out/'summary.json',dict(aggregate=aggregate,rows=rows,ensembles=False))
    c.write(args.out/'runner_verification.json',dict(verified=True,models=len(rows),exact_prediction_replay_error=0.,teacher_keys_exact=True,source_hashes_unchanged=True))
    recipe.emit('JOINT_VERIFIED',aggregate)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('run','verify'))
    p.add_argument('--out',type=Path,required=True);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--source-arm',default='gene02_task_teacher');p.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    p.add_argument('--seeds',nargs='+',type=int,choices=x.SEEDS,default=[123460]);args=p.parse_args()
    assert os.environ.get('GITHUB_ACTIONS')=='true' and socket.gethostname()=='mantra-rico-l4'
    assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name(0)
    c.base.seed_all(x.SEEDS[0]);stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
