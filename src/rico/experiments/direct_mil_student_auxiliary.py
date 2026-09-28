"""Fresh student reconstruction and late alignment decay, with loss traces.

All targets originate from measured FIT responses. The auxiliary coefficient
head is training-only and never contributes to an inference prediction.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.experiments import direct_mil_anchor_fade as fade

cross, prior, core, base = fade.cross, fade.prior, fade.core, fade.base
sha, write, emit, cpu = fade.sha, fade.write, fade.emit, fade.cpu
SEEDS = (123460, 123461)
VARIANTS = {
    'baseline': dict(reconstruction=0., alignment_decay=False),
    'reconstruct': dict(reconstruction=.1, alignment_decay=False),
    'align_fade': dict(reconstruction=0., alignment_decay=True),
    'combined': dict(reconstruction=.1, alignment_decay=True),
}
ARMS = {f'{v}_t{t}_s{s}': dict(variant=v, teacher_seed=t, student_seed=s, anchor_dims=128)
        for v in VARIANTS for t in SEEDS for s in SEEDS}
SAVE_EPOCHS = (0, 8, 16, 24, 32)


def make_model(device, variant, teacher_seed, student_seed, anchor_dims=128):
    assert variant in VARIANTS and anchor_dims in (32, 128)
    model = fade.make_model(device, 'fade10', teacher_seed, student_seed)
    devices = [torch.cuda.current_device()] if torch.device(device).type == 'cuda' else []
    # Extra head initialization cannot perturb the matched encoder initialization.
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(student_seed+701)
        model.auxiliary = nn.Linear(128, 210).to(device)
    return model


def alignment_weight(variant, epoch):
    if not VARIANTS[variant]['alignment_decay'] or epoch <= 16:
        return 1.
    return max(.1, 1.-.9*(epoch-16)/16)


def student_terms(model, fit, keys, idx, variant, epoch):
    c, x = fit['memory'], fit['features']
    q = model.student(x, fit['graph'], idx, use_text=True)
    prediction, weights = model.retrieve(q, x[idx, :64], keys, x[:, :64], c, idx)
    assert float(weights[torch.arange(len(idx), device=idx.device), idx].max()) == 0.
    raw_alignment = 1-F.cosine_similarity(q, keys[idx], dim=1).mean()
    raw_reconstruction = F.mse_loss(model.auxiliary(q), (c[idx]-fit['mean'])/fit['std'])
    raw_correlation = 1-base.rowcorr_t(prediction, c[idx]).mean()
    aw, rw = alignment_weight(variant, epoch), VARIANTS[variant]['reconstruction']
    coefficient = F.mse_loss(prediction, c[idx])
    correlation = .2*raw_correlation
    alignment = aw*raw_alignment
    geometry = prior.PROXIMAL*model.proximity()
    # Preserve the original operation order exactly in the baseline arm.
    total = sum((coefficient, correlation, alignment, geometry))
    if rw:
        total = total+rw*raw_reconstruction
    parts = dict(retrieval_coefficient=coefficient, retrieval_correlation_raw=raw_correlation,
        retrieval_correlation_weighted=correlation, alignment_raw=raw_alignment,
        alignment_weighted=alignment, reconstruction_raw=raw_reconstruction,
        reconstruction_weighted=rw*raw_reconstruction, metric_regularization=geometry,
        total=total)
    return total, parts


def gradient_probe(model, fit, keys, idx, variant, epoch):
    """Pre-clipping gradients on the same128 FIT queries at every epoch.

    Scope is the shared student/GNN parameters, excluding the auxiliary head and
    metric. autograd.grad does not mutate .grad or take an optimizer step.
    """
    model.eval()
    _, parts = student_terms(model, fit, keys, idx, variant, epoch)
    params = list(model.student.parameters())
    objectives = dict(response=parts['retrieval_coefficient']+parts['retrieval_correlation_weighted'],
                      alignment=parts['alignment_raw'], reconstruction=parts['reconstruction_raw'])
    gradients = {}
    for name, term in objectives.items():
        values = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        gradients[name] = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                                     for p, g in zip(params, values)])
    aw, rw = alignment_weight(variant, epoch), VARIANTS[variant]['reconstruction']
    scales = dict(response=1., alignment=aw, reconstruction=rw)
    result = dict(raw_norms={k:float(g.norm()) for k,g in gradients.items()},
                  weighted_norms={k:float(g.norm())*scales[k] for k,g in gradients.items()},
                  cosine={})
    for a,b in (('alignment','response'),('reconstruction','response'),('alignment','reconstruction')):
        x,y=gradients[a],gradients[b]
        denominator=x.norm()*y.norm()
        result['cosine'][a+'_vs_'+b] = float(x@y/denominator) if float(denominator)>1e-20 else None
    result['combined_shared_norm'] = float(sum(gradients[k]*scales[k] for k in gradients).norm())
    assert all(np.isfinite(v) for group in ('raw_norms','weighted_norms') for v in result[group].values())
    return result


@torch.no_grad()
def fit_losses(model, fit, keys, variant, epoch):
    model.eval()
    idx = torch.arange(len(keys), device=keys.device)
    _, parts = student_terms(model, fit, keys, idx, variant, epoch)
    return {k:float(v) for k,v in parts.items()}


def teacher_terms(model, fit, bank, idx, target, coordinates, epoch, dims):
    weight = fade.anchor_weight('fade10', epoch)
    total, parts = fade.teacher_loss(model, fit, bank, idx, target, 0., coordinates,
                                     weight if dims==128 else 0.)
    if dims==32:
        keys,_=model.teacher(fit['identity'][idx],fit['bag'][idx],fit['mask'][idx])
        partial=1-F.cosine_similarity(keys[:,:32],coordinates[idx,:32],dim=1).mean()
        total=total+weight*partial
        parts['coordinate_anchor']=partial
    parts['coordinate_anchor_weighted']=weight*parts['coordinate_anchor']
    parts['total']=total
    return total,parts


def train_teacher(model, fit, target, coordinates, folder, seed, dims):
    folder.mkdir(parents=True)
    torch.save(cpu(model.teacher.state_dict()), folder/'initial_state.pt')
    opt=torch.optim.AdamW(model.teacher.parameters(),lr=.001,weight_decay=.0001,fused=True)
    generator=torch.Generator(device=fit['memory'].device).manual_seed(prior.SEED+91)
    history=[]
    for epoch in range(1,16):
        model.eval()
        with torch.no_grad():bank,_=core.teacher_outputs(model,fit)
        model.train();order=torch.randperm(len(bank),generator=generator,device=bank.device)
        sums={}
        for start in range(0,len(bank),128):
            idx=order[start:start+128]
            loss,parts=teacher_terms(model,fit,bank,idx,target,coordinates,epoch,dims)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.teacher.parameters(),5.,error_if_nonfinite=True);opt.step()
            for k,v in parts.items():sums[k]=sums.get(k,0.)+len(idx)*float(v.detach())
        stats,keys=fade.bank_statistics(model,fit,target)
        row=dict(seed=seed,anchor_dims=dims,epoch=epoch,anchor_weight=fade.anchor_weight('fade10',epoch),
                 training={k:v/len(bank) for k,v in sums.items()},
                 first32_key_energy_fraction=float(keys[:,:32].square().sum(1).mean()),**stats)
        history.append(row)
        write(folder/'training.json',dict(history=history,selected_epoch=15,selection='Fixed in advance',old_predictor_supervision=False))
        if epoch in (1,5,10,15):emit('TEACHER',row)
    state=copy.deepcopy(cpu(model.teacher.state_dict()))
    torch.save(dict(state_dict=state,teacher_seed=seed,anchor_dims=dims,epoch=15),folder/'epoch15.pt')
    np.save(folder/'keys.npy',keys.cpu().numpy())
    return state


def preflight(fit, device):
    small=core.tiny_fit(fit)
    a=make_model(device,'baseline',SEEDS[0],SEEDS[0])
    b=fade.make_model(device,'fade10',SEEDS[0],SEEDS[0])
    assert cross.equal_state({k:v for k,v in a.state_dict().items() if not k.startswith('auxiliary.')},b.state_dict())
    a.teacher.requires_grad_(False);a.eval();b.eval()
    with torch.no_grad():keys,_=core.teacher_outputs(a,small)
    idx=torch.arange(len(keys),device=device)
    loss,_=student_terms(a,small,keys,idx,'baseline',0)
    old,_=prior.student_terms(b,small,keys,idx)
    torch.testing.assert_close(loss,old,atol=0,rtol=0)
    _,parts=student_terms(a,small,keys,idx,'reconstruct',1)
    grads=torch.autograd.grad(parts['reconstruction_raw'],list(a.student.parameters())+list(a.auxiliary.parameters()),allow_unused=True)
    assert any(g is not None and float(g.norm())>0 for g in grads[:-2])
    assert any(g is not None and float(g.norm())>0 for g in grads[-2:])
    # Changing the auxiliary head cannot affect the deployed retrieval path.
    with torch.no_grad():
        q=a.student(small['features'],small['graph'],idx,use_text=True)
        before,_=a.retrieve(q,small['features'][idx,:64],keys,small['features'][:,:64],small['memory'],idx)
        for param in a.auxiliary.parameters():param.add_(100.)
        q=a.student(small['features'],small['graph'],idx,use_text=True)
        after,_=a.retrieve(q,small['features'][idx,:64],keys,small['features'][:,:64],small['memory'],idx)
        torch.testing.assert_close(before,after,atol=0,rtol=0)
    assert alignment_weight('align_fade',16)==1 and abs(alignment_weight('align_fade',32)-.1)<1e-12
    return dict(baseline_loss_and_initialization_parity=True, auxiliary_gradients_reach_student_and_head=True,
                auxiliary_head_inference_independence=True, alignment_schedule_verified=True,
                no_old_predictor_supervision=True)


def summary(rows, epoch, group='variant'):
    chosen=[r for r in rows if r['student_epoch']==epoch];result={}
    for variant in sorted({r[group] for r in chosen}):
        rr=[r for r in chosen if r[group]==variant]
        result[str(variant)]=dict(mean_HOLD=float(np.mean([r['hold_PD'] for r in rr])),
            worst_HOLD=min(r['hold_PD'] for r in rr),best_HOLD=max(r['hold_PD'] for r in rr),
            mean_TUNE=float(np.mean([r['tune_PD'] for r in rr])),
            teacher_seed_gaps={str(s):max(r['hold_PD'] for r in rr if r['student_seed']==s)-min(r['hold_PD'] for r in rr if r['student_seed']==s) for s in SEEDS})
    return dict(student_epoch=epoch,rows=chosen,summary=result)


def save(out, model, opt, data, arm, config, epoch, rows, records):
    name=f'{arm}_student{epoch}';path='checkpoints/'+name+'.pt'
    torch.save(dict(state_dict=cpu(model.state_dict()),optimizer=cpu(opt.state_dict()),config=config,student_epoch=epoch),out/path)
    metrics,predictions,keys=cross.evaluate(model,*data)
    # This common-reference loss remains useful for matched comparisons. The
    # actual scheduled objective and all raw/weighted components are in logs/.
    metrics['fit_reference_loss']=metrics.pop('fit_loss')
    expected=np.load(out/'teachers'/('d'+str(config['anchor_dims']))/str(config['teacher_seed'])/'keys.npy')
    np.testing.assert_array_equal(keys,expected)
    for split,value in predictions.items():np.savez_compressed(out/'predictions'/(name+'_'+split+'.npz'),**value)
    row=dict(config=name,arm=arm,student_epoch=epoch,active_models=1,**config,**metrics)
    rows.append(row);records.append(dict(config=name,path=path,sha256=sha(out/path)));emit('CHECKPOINT',row)


def train_students(out, data, states, arms):
    fit=data[0];device=fit['memory'].device
    probe=torch.randperm(len(fit['memory']),generator=torch.Generator().manual_seed(prior.SEED+8701))[:128].to(device)
    write(out/'gradient_probe.json',dict(indices=probe.cpu().tolist(),scope='Shared student/GNN parameters; pre-clipping, fixed FIT128; no optimizer update',teacher_frozen=True))
    rows,records,history=[],[],[]
    for arm,config in arms.items():
        variant,t,s,d=(config[k] for k in ('variant','teacher_seed','student_seed','anchor_dims'))
        model=make_model(device,**config)
        torch.save(cpu(model.state_dict()),out/('initial_'+arm+'.pt'))
        model.teacher.load_state_dict(states[d,t]);model.teacher.requires_grad_(False);model.eval()
        with torch.no_grad():keys,_=core.teacher_outputs(model,fit)
        scorer=[p for n,p in model.named_parameters() if not n.startswith(('teacher.','student.','auxiliary.'))]
        opt=torch.optim.AdamW([dict(params=list(model.student.parameters())+list(model.auxiliary.parameters()),weight_decay=.0001),
            dict(params=scorer,weight_decay=0.)],lr=.001,fused=True)
        generator=torch.Generator(device=device).manual_seed(prior.SEED+29)
        logs=[dict(epoch=0,alignment_weight=alignment_weight(variant,0),reconstruction_weight=VARIANTS[variant]['reconstruction'],
                   full_fit=fit_losses(model,fit,keys,variant,0),gradient_probe=gradient_probe(model,fit,keys,probe,variant,0))]
        save(out,model,opt,data,arm,config,0,rows,records)
        for epoch in range(1,33):
            lr=.001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
            opt.param_groups[0]['lr']=lr;opt.param_groups[1]['lr']=.1*lr
            model.train();model.teacher.eval();order=torch.randperm(len(keys),generator=generator,device=device)
            sums={};norm_sum=0.;clip_count=0;steps=0
            for start in range(0,len(order),128):
                idx=order[start:start+128];loss,parts=student_terms(model,fit,keys,idx,variant,epoch)
                opt.zero_grad(set_to_none=True);loss.backward()
                assert all(p.grad is None for p in model.teacher.parameters())
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                norm_sum+=float(norm);clip_count+=int(float(norm)>5);steps+=1;opt.step()
                for k,v in parts.items():sums[k]=sums.get(k,0.)+len(idx)*float(v.detach())
            row=dict(epoch=epoch,lr=lr,alignment_weight=alignment_weight(variant,epoch),
                reconstruction_weight=VARIANTS[variant]['reconstruction'],
                minibatch={k:v/len(keys) for k,v in sums.items()},
                full_fit=fit_losses(model,fit,keys,variant,epoch),
                gradient_probe=gradient_probe(model,fit,keys,probe,variant,epoch),
                mean_preclip_global_gradient_norm=norm_sum/steps,clipped_minibatch_fraction=clip_count/steps)
            logs.append(row);history.append(dict(arm=arm,**row))
            write(out/'logs'/(arm+'.json'),dict(arm=arm,config=config,epochs=logs))
            if epoch in SAVE_EPOCHS:
                assert cross.equal_state(cpu(model.teacher.state_dict()),states[d,t])
                save(out,model,opt,data,arm,config,epoch,rows,records)
                write(out/'progress.json',dict(rows=rows,history=history))
                emit('LOSSES',dict(arm=arm,**row))
        del model,opt
    return rows,records,history


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    for name in ('teachers','checkpoints','predictions','logs'):(out/name).mkdir()
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    data=prior.load_inputs(out,device);fit=data[0]
    coordinates,target=fade.response_targets(fit,out)
    write(out/'preflight.json',preflight(fit,device))
    write(out/'protocol.json',dict(arms=ARMS,teacher_epochs=15,student_epochs=32,primary_endpoint=32,secondary_endpoint=16,
        teacher_anchor='Full128, weight1 through5 then linear to0.1 by15, measured FIT response SVD',
        auxiliary='Linear128->210 on normalized student query; standardized observed FIT coefficient MSE, weight0.1 when active; never used at inference',
        student_alignment='Weight1 through16; late-decay variants linearly reduce to0.1 at32',
        logging='Every epoch: raw/weighted minibatch and full-FIT losses; fixed FIT128 shared-student gradient norms and cosines before clipping',
        fit_reference_loss='Legacy full-alignment loss without auxiliary; actual objective in logs',
        fresh_scope='Teacher, student/GNN, metric and auxiliary head; fixed inputs retained',
        old_predictor_supervision=False,joint_updates=0,ensembles=False,HOLD_used_for_development=True,HOLD_used_for_checkpoint_selection=False))
    states={}
    for t in SEEDS:
        model=make_model(device,'baseline',t,SEEDS[0])
        states[128,t]=train_teacher(model,fit,target,coordinates,out/'teachers'/'d128'/str(t),t,128)
        del model
    rows,records,history=train_students(out,data,states,ARMS)
    previous=json.loads(Path('reports/anchor_fade_20260928/results.json').read_text())
    checks=[]
    for row in rows:
        if row['variant']!='baseline':continue
        old=next(x for x in previous['rows'] if x['mode']=='fade10' and all(x[k]==row[k] for k in ('teacher_seed','student_seed','student_epoch')))
        err=max([abs(row[k]-old[k]) for k in ('hold_PD','tune_PD','temperature')]+[abs(row['fit_reference_loss']-old['fit_loss'])])
        assert err<1e-7,(row['config'],err)
        checks.append(dict(config=row['config'],max_error=err))
    write(out/'anchor_verification.json',dict(verified=True,max_error=max(x['max_error'] for x in checks),rows=checks))
    write(out/'results.json',dict(rows=rows,history=history,primary=summary(rows,32),secondary=summary(rows,16),
          no_old_predictor_supervision=True,HOLD_used_for_checkpoint_selection=False))
    write(out/'model_manifest.json',dict(checkpoints=records,files_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}))
    emit('COMPLETE',summary(rows,32)['summary'])


def verify(out):
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    manifest=json.loads((out/'model_manifest.json').read_text());results=json.loads((out/'results.json').read_text())
    for name,digest in manifest['files_sha256'].items():assert sha(out/name)==digest,name
    data=core.load_saved(out,device);errors={}
    for path in sorted(out.glob('initial_*.pt')):
        arm=path.stem.removeprefix('initial_')
        config=next(r for r in results['rows'] if r['arm']==arm)
        args={k:config[k] for k in ('variant','teacher_seed','student_seed','anchor_dims')}
        model=make_model(device,**args)
        assert cross.equal_state(model.state_dict(),torch.load(path,map_location=device,weights_only=True))
    for rec in manifest['checkpoints']:
        payload=torch.load(out/rec['path'],map_location=device,weights_only=True);config=payload['config']
        model=make_model(device,**config);model.load_state_dict(payload['state_dict'])
        metrics,predictions,keys=cross.evaluate(model,*data);metrics['fit_reference_loss']=metrics.pop('fit_loss')
        row=next(r for r in results['rows'] if r['config']==rec['config'])
        expected=np.load(out/'teachers'/('d'+str(config['anchor_dims']))/str(config['teacher_seed'])/'keys.npy')
        errors[row['config']+'/keys']=float(np.abs(keys-expected).max())
        for k,v in metrics.items():errors[row['config']+'/'+k]=abs(v-row[k])
        log=json.loads((out/'logs'/(row['arm']+'.json')).read_text())['epochs'][row['student_epoch']]
        current=fit_losses(model,data[0],torch.tensor(keys,device=device),config['variant'],row['student_epoch'])
        for k,v in current.items():errors[row['config']+'/loss/'+k]=abs(v-log['full_fit'][k])
        for split in ('tune','hold'):
            with np.load(out/'predictions'/(row['config']+'_'+split+'.npz'),allow_pickle=False) as z:
                for k,v in predictions[split].items():errors[row['config']+'/'+split+'/'+k]=float(np.abs(v-z[k]).max())
    assert max(errors.values())<=1e-6
    write(out/'runner_verification.json',dict(verified=True,fresh_process=True,fresh_initialization_verified=True,
        no_old_predictor_supervision=True,teacher_frozen_verified=True,loss_logs_verified=True,
        auxiliary_head_inference_independence=True,model_count=len(manifest['checkpoints']),max_error=max(errors.values()),errors=errors))
    emit('VERIFIED',dict(models=len(manifest['checkpoints']),max_error=max(errors.values())))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run','verify'));parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();globals()[args.command](args.out)


if __name__=='__main__':main()
