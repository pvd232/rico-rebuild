"""Fresh full fading-anchor teacher; optimized readout or donor-withholding students.

VarPro solves a full-FIT regularized affine coefficient decoder at every update.
Episodic training hides 20% of FIT donors, including the current minibatch, from
retrieval, observed graph clamps and every local KNN proxy. Frozen upstream
supervised descriptors/projections are retained: this is donor regularization,
not a claim of fully cross-fitted upstream preprocessing.
"""
from __future__ import annotations
import argparse,copy,json,math,shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments import direct_mil_student_auxiliary as engine

fade,core,prior,cross,base=engine.fade,engine.core,engine.prior,engine.cross,engine.base
write,emit,sha,cpu=engine.write,engine.emit,engine.sha,engine.cpu
TEACHERS=(123460,123461)
STUDENTS=(123460,123461)
VARIANTS=('baseline','varpro','episodic')
RIDGE=1e-4
RECONSTRUCTION_WEIGHT=.1
HIDE_FRACTION=.20
SAVE_EPOCHS=(0,8,16,24,32)


def make_model(device,variant,teacher_seed,student_seed,anchor_dims=128):
    assert variant in ('baseline','varpro','episodic','combined') and anchor_dims==128
    old_base,old_head=base.SEED,prior.teacher_arch.heads.SEED
    try:
        base.SEED=teacher_seed;prior.teacher_arch.heads.SEED=teacher_seed
        model=prior.StagedModel(device,'full',teacher_seed)
        base.SEED=student_seed;base.seed_all(student_seed+23)
        model.student=core.GraphStudent(device)
    finally:base.SEED,prior.teacher_arch.heads.SEED=old_base,old_head
    with torch.no_grad():model.log_temperature.fill_(math.log(.115))
    model.teacher=fade.CoordinateTeacher(model.teacher,False)
    devices=[torch.cuda.current_device()] if torch.device(device).type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(student_seed+701)
        # Retained solely for byte-matched initialization/control; never trained.
        model.auxiliary=nn.Linear(128,210).to(device)
    return model


def solve_decoder(q,target):
    """Minimize MSE(QW+b,T) + RIDGE*sum(W**2)/210 in float64.

    RIDGE is fixed, bias is unpenalized, and covariance uses division by N.
    No gradient is required through this exact stationary solution (envelope
    theorem); preflight compares with differentiation through torch.linalg.solve.
    """
    q,t=q.double(),target.double();qm,tm=q.mean(0),t.mean(0)
    x,y=q-qm,t-tm
    a=x.T@x/len(x)+RIDGE*torch.eye(q.shape[1],dtype=q.dtype,device=q.device)
    rhs=x.T@y/len(x)
    w=torch.linalg.solve(a,rhs);b=tm-qm@w
    return w,b


def decoder_terms(q,target,w,b):
    mse=F.mse_loss(q.double()@w+b,target.double())
    penalty=RIDGE*w.square().sum()/target.shape[1]
    return mse,penalty


def varpro(model,fit):
    idx=torch.arange(len(fit['memory']),device=fit['memory'].device)
    q=model.student(fit['features'],fit['graph'],idx,use_text=True)
    target=(fit['memory']-fit['mean'])/fit['std']
    with torch.no_grad():w,b=solve_decoder(q,target)
    mse,penalty=decoder_terms(q,target,w,b)
    return mse,penalty,w,b


@torch.no_grad()
def decoder_diagnostic(model,fit):
    q=model.query(fit['features'],fit['graph']);t=(fit['memory']-fit['mean'])/fit['std']
    w,b=solve_decoder(q,t);mse,penalty=decoder_terms(q,t,w,b)
    permutation=torch.randperm(len(q),generator=torch.Generator().manual_seed(prior.SEED+9419)).to(q.device)
    folds=torch.empty(len(q),dtype=torch.long,device=q.device);folds[permutation]=torch.arange(len(q),device=q.device)%5
    prediction=torch.empty_like(t,dtype=torch.float64)
    for fold in range(5):
        train=folds!=fold;test=~train
        cw,cb=solve_decoder(q[train],t[train]);prediction[test]=q[test].double()@cw+cb
    centered=q.double()-q.double().mean(0)
    normal=(centered.T@centered/len(q)+RIDGE*torch.eye(128,device=q.device,dtype=torch.float64))@w-centered.T@(t.double()-t.double().mean(0))/len(q)
    row=dict(optimal_fit_mse=float(mse),ridge_penalty=float(penalty),fivefold_fit_mse=float(F.mse_loss(prediction,t.double())),
             zero_predictor_mse=float(t.square().mean()),decoder_weight_norm=float(w.norm()),normal_equation_max_error=float(normal.abs().max()),
             scope='Readout-only FIT fivefold diagnostic; student embeddings and upstream processing were trained on all FIT. Not OOS model validation.')
    assert row['normal_equation_max_error']<1e-8
    return row,(w,b)


class EpisodeGraph:
    def __init__(self,fit,context,out,*,load=False):
        device=fit['memory'].device
        if load:
            state=torch.load(out/'episode_graph_inputs.pt',map_location=device,weights_only=True)
            self.__dict__.update(state);return
        manifest=json.loads((out/'input_manifest.json').read_text())['files']
        topology=Path(manifest['graph_topology_and_donors']['path'])
        assert sha(topology)==manifest['graph_topology_and_donors']['sha256']
        with np.load(topology,allow_pickle=False) as z:
            nodes={s:torch.tensor(z['nodes_'+s],device=device) for s in ('fit','tune','hold')}
        roots=torch.cat([nodes[s][:,0] for s in nodes]);n=int(roots.max())+1
        assert len(roots.unique())==n and len(roots)==n
        family=torch.empty(n,64,device=device)
        for s in nodes:family[nodes[s][:,0]]=context['features'][s][:,:64]
        ff=family[nodes['fit'][:,0]]
        normalized=F.normalize((family-ff.mean(0))/ff.std(0,unbiased=False).clamp_min(1e-6),dim=1)
        self.similarity=normalized@normalized[nodes['fit'][:,0]].T
        self.nodes=nodes['fit'];self.row_for_node=torch.full((n,),-1,device=device,dtype=torch.long)
        self.row_for_node[nodes['fit'][:,0]]=torch.arange(len(ff),device=device)
        with np.load(out/'teacher_cell_selection.npz',allow_pickle=False) as z:basis=z['basis']
        c=fit['memory'].cpu().numpy()@basis
        self.values=torch.tensor((c-c.mean(0,keepdims=True))/np.maximum(c.std(0,keepdims=True),1e-6),device=device)
        self.n=len(ff)
        torch.save(cpu(self.__dict__),out/'episode_graph_inputs.pt')

    def hide(self,idx,generator):
        hidden=torch.zeros(self.n,dtype=torch.bool,device=idx.device);hidden[idx]=True
        count=max(len(idx),math.ceil(HIDE_FRACTION*self.n))
        pool=torch.where(~hidden)[0]
        order=torch.randperm(len(pool),generator=generator,device=idx.device)
        hidden[pool[order[:count-len(idx)]]]=True
        return hidden

    def build(self,fit,idx,hidden=None,*,values=None):
        values=self.values if values is None else values
        nodes=self.nodes[idx];logits=self.similarity[nodes].clone()
        logits.scatter_(2,idx[:,None,None].expand(-1,21,1),-torch.inf)
        if hidden is not None:logits.masked_fill_(hidden[None,None],-torch.inf)
        top=torch.topk(logits,16,dim=-1);kw=(top.values/.18).softmax(-1)
        assert torch.isfinite(top.values).all()
        proxy=(kw[...,None]*values[top.indices]).sum(2)
        row=self.row_for_node[nodes]
        observed=(row>=0)&(row!=idx[:,None])
        if hidden is not None:
            observed &= ~hidden[row.clamp_min(0)]
            assert not hidden[top.indices].any()
        seed=torch.where(observed[...,None],values[row.clamp_min(0)],proxy)
        assert not observed[:,0].any()
        graph={k:v[idx] for k,v in fit['graph'].items()}
        graph.update(seed=seed,observed=observed)
        return graph


def student_query(model,fit,idx,episode=None,hidden=None):
    if hidden is None:return model.student(fit['features'],fit['graph'],idx,use_text=True)
    graph=episode.build(fit,idx,hidden)
    return model.student(fit['features'][idx],graph,torch.arange(len(idx),device=idx.device),use_text=True)


def retrieve(model,fit,keys,q,idx,hidden=None,*,memory=None):
    c=fit['memory'] if memory is None else memory;x=fit['features']
    if hidden is None:return model.retrieve(q,x[idx,:64],keys,x[:,:64],c,idx)
    logits=model.embed(q,x[idx,:64])@model.embed(keys,x[:,:64]).T/model.log_temperature.exp()
    logits=logits.masked_fill(hidden[None],-torch.inf).scatter(1,idx[:,None],-torch.inf)
    weights=logits.softmax(1)
    assert float(weights[:,hidden].abs().max())==0
    return weights@c,weights


def terms(model,fit,keys,idx,variant,epoch,episode=None,hidden=None):
    if variant=='baseline':return engine.student_terms(model,fit,keys,idx,'baseline',epoch)
    q=student_query(model,fit,idx,episode,hidden);pred,weights=retrieve(model,fit,keys,q,idx,hidden)
    c=fit['memory'];coefficient=F.mse_loss(pred,c[idx]);raw_corr=1-base.rowcorr_t(pred,c[idx]).mean()
    raw_align=1-F.cosine_similarity(q,keys[idx],dim=1).mean();geometry=prior.PROXIMAL*model.proximity()
    total=sum((coefficient,.2*raw_corr,raw_align,geometry))
    mse,penalty=total.new_zeros(()),total.new_zeros(())
    if variant in ('varpro','combined'):
        # Auxiliary objective uses the full ordinary FIT graph, independently of
        # the episodic response minibatch. This is explicitly the combined recipe.
        mse,penalty,_,_=varpro(model,fit);total=total+RECONSTRUCTION_WEIGHT*(mse+penalty)
    parts=dict(retrieval_coefficient=coefficient,retrieval_correlation_raw=raw_corr,retrieval_correlation_weighted=.2*raw_corr,
        alignment_raw=raw_align,alignment_weighted=raw_align,reconstruction_raw=mse,reconstruction_weighted=RECONSTRUCTION_WEIGHT*mse,
        decoder_ridge_raw=penalty,decoder_ridge_weighted=RECONSTRUCTION_WEIGHT*penalty,metric_regularization=geometry,total=total)
    return total,parts


@torch.no_grad()
def full_losses(model,fit,keys,variant,epoch):
    model.eval();idx=torch.arange(len(keys),device=keys.device)
    _,parts=terms(model,fit,keys,idx,variant,epoch)
    return {k:float(v) for k,v in parts.items()}


def gradient_probe(model,fit,keys,idx,variant,episode,epoch):
    model.eval();hidden=None
    if variant in ('episodic','combined'):
        hidden=episode.hide(idx,torch.Generator(device=idx.device).manual_seed(prior.SEED+7441))
    q=student_query(model,fit,idx,episode,hidden);pred,_=retrieve(model,fit,keys,q,idx,hidden)
    objectives=dict(response=F.mse_loss(pred,fit['memory'][idx])+.2*(1-base.rowcorr_t(pred,fit['memory'][idx]).mean()),
        alignment=1-F.cosine_similarity(q,keys[idx],dim=1).mean())
    if variant in ('varpro','combined'):
        with torch.no_grad():
            q_all=model.query(fit['features'],fit['graph']);w,b=solve_decoder(q_all,(fit['memory']-fit['mean'])/fit['std'])
        # For combined, probe reconstruction on its actual ordinary graph path.
        qr=model.student(fit['features'],fit['graph'],idx,use_text=True)
        objectives['reconstruction']=decoder_terms(qr,(fit['memory'][idx]-fit['mean'])/fit['std'],w,b)[0]
    params=list(model.student.parameters());grad={}
    for name,loss in objectives.items():
        gg=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        grad[name]=torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(params,gg)])
    weight={name:(RECONSTRUCTION_WEIGHT if name=='reconstruction' else 1.) for name in grad}
    result=dict(raw_norms={n:float(g.norm()) for n,g in grad.items()},weighted_norms={n:float(g.norm())*weight[n] for n,g in grad.items()},cosine={})
    for a,b in [('alignment','response'),('reconstruction','response'),('alignment','reconstruction')]:
        if a in grad and b in grad:result['cosine'][a+'_vs_'+b]=float(F.cosine_similarity(grad[a],grad[b],dim=0))
    result['combined_shared_norm']=float(sum(grad[n]*weight[n] for n in grad).norm())
    return result


def preflight(fit,context,episode,device):
    for t in TEACHERS:
        for s in STUDENTS:
            a=make_model(device,'baseline',t,s);b=engine.make_model(device,'baseline',t,s)
            assert cross.equal_state(a.state_dict(),b.state_dict())
    gen=torch.Generator(device=device).manual_seed(9842)
    q=torch.randn(39,8,device=device,dtype=torch.float64,generator=gen,requires_grad=True)
    target=torch.randn(39,5,device=device,dtype=torch.float64,generator=gen)
    w,b=solve_decoder(q,target);full=sum(decoder_terms(q,target,w,b));g1,=torch.autograd.grad(full,q)
    wd,bd=solve_decoder(q.detach(),target);fixed=sum(decoder_terms(q,target,wd,bd));g2,=torch.autograd.grad(fixed,q)
    assert float((g1-g2).abs().max())<1e-8
    idx=torch.arange(128,device=device);reconstructed=episode.build(fit,idx)
    graph_error=max(float((reconstructed[k]-fit['graph'][k][idx]).abs().max()) for k in ('seed','text','root_weight','child_weight'))
    assert graph_error<5e-5,graph_error
    assert torch.equal(reconstructed['observed'],fit['graph']['observed'][idx])
    hidden=episode.hide(idx,torch.Generator(device=device).manual_seed(9451));masked=episode.build(fit,idx,hidden)
    poison=episode.values.clone();poison[hidden]=torch.randn(poison[hidden].shape,device=device,generator=gen)*100
    changed=episode.build(fit,idx,hidden,values=poison)
    assert torch.equal(masked['seed'],changed['seed']) and torch.equal(masked['observed'],changed['observed'])
    a=make_model(device,'baseline',TEACHERS[0],STUDENTS[0]);a.teacher.requires_grad_(False)
    with torch.no_grad():keys,_=core.teacher_outputs(a,fit);query=student_query(a,fit,idx,episode,hidden)
    pred,weights=retrieve(a,fit,keys,query,idx,hidden)
    poison_c=fit['memory'].clone();poison_c[hidden]+=100
    poison_k=keys.clone();poison_k[hidden]=torch.randn(poison_k[hidden].shape,device=device,generator=gen)
    other,_=retrieve(a,fit,poison_k,query,idx,hidden,memory=poison_c)
    assert torch.equal(pred,other)
    total,_=terms(a,fit,keys,idx,'varpro',0);total.backward()
    assert core.grad_norm(a.student.parameters())>0 and a.matrix.grad is not None
    assert all(p.grad is None for p in a.teacher.parameters())
    # Training-only readout is never consulted by query/retrieve.
    with torch.no_grad():
        before=a.query(fit['features'],fit['graph'])
        for param in a.auxiliary.parameters():param.add_(100)
        after=a.query(fit['features'],fit['graph'])
        assert torch.equal(before,after)
    return dict(initialization_matches_prior=True,varpro_envelope_gradient_error=float((g1-g2).abs().max()),
        unmasked_graph_reconstruction_error=graph_error,hidden_response_poison_graph_error=0.,hidden_response_poison_prediction_error=0.,
        hidden_donor_weight_max=float(weights[:,hidden].abs().max()),auxiliary_inference_independent=True,teacher_frozen=True,
        hidden_fraction=float(hidden.float().mean()),no_old_predictor_supervision=True,
        upstream_limit='Frozen supervised descriptors and response projection remain FIT-derived; masking controls graph seed and donor paths only')


def save(out,model,opt,data,arm,config,epoch,rows,records,logs):
    engine.save(out,model,opt,data,arm,config,epoch,rows,records)
    diagnostic,(w,b)=decoder_diagnostic(model,data[0])
    logs[-1]['decoder_diagnostic']=diagnostic
    path=out/'readouts'/(rows[-1]['config']+'.pt')
    torch.save(dict(weight=cpu(w),bias=cpu(b),ridge=RIDGE,diagnostic=diagnostic),path)
    rows[-1]['decoder_diagnostic']=diagnostic


def run(out,variants=VARIANTS,teachers=TEACHERS):
    out.mkdir(parents=True,exist_ok=False)
    for n in ('teachers','checkpoints','predictions','logs','readouts'):(out/n).mkdir()
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    data=prior.load_inputs(out,device);fit,context=data[:2]
    episode=EpisodeGraph(fit,context,out)
    coordinates,target=fade.response_targets(fit,out)
    checks=preflight(fit,context,episode,device);write(out/'preflight.json',checks);emit('PREFLIGHT',checks)
    arms={f'{v}_t{t}_s{s}':dict(variant=v,teacher_seed=t,student_seed=s,anchor_dims=128) for v in variants for t in teachers for s in STUDENTS}
    write(out/'protocol.json',dict(arms=arms,teacher_epochs=15,student_epochs=32,primary_endpoint=32,secondary_endpoint=16,
        teacher_anchor='Full128; weight1 through5, linearly to0.1 at15. Frozen for student training.',student_alignment_weight=1.,
        varpro=dict(weight=RECONSTRUCTION_WEIGHT,ridge=RIDGE,objective='Full-FIT standardized coefficient MSE plus ridge, analytically minimized over affine readout at every optimizer update; envelope gradient',inference_use=False),
        episodic=dict(hidden_fraction=HIDE_FRACTION,includes_all_current_queries=True,knn='Recompute exact top16 among surviving FIT donors for every node in the two-hop graph',clamps='Only visible FIT responses may be clamped',inference='Original complete FIT memory and original graph'),
        reconstruction_scope='Full ordinary FIT graph, including in combined arm; episodic mask governs the student retrieval/alignment minibatch',
        training_splits=['fit'],old_predictor_supervision=False,ensembles=False,joint_updates=0,
        fixed_upstream='FIT-derived biological descriptors, response projection, graph topology, control predictor and readout unchanged; not full upstream cross-fitting',
        HOLD_used_for_development=True,HOLD_used_for_checkpoint_selection=False,
        promise_rule='Mean HOLD gain at least0.0002, at least3/4 paired wins, and worst HOLD no more than0.0001 below baseline before third-teacher confirmation',
        combination_rule='Only if both single changes improve mean HOLD by at least0.0001'))
    states={}
    for t in teachers:
        model=make_model(device,'baseline',t,STUDENTS[0]);states[t]=engine.train_teacher(model,fit,target,coordinates,out/'teachers'/'d128'/str(t),t,128);del model
    probe=torch.randperm(len(fit['memory']),generator=torch.Generator().manual_seed(prior.SEED+8701))[:128].to(device)
    write(out/'gradient_probe.json',dict(indices=probe.cpu().tolist(),scope='Shared student/GNN pre-clipping gradients, fixed FIT128; VarPro readout solved on all FIT; fixed withheld set in episodic probe',teacher_frozen=True))
    rows,records,history=[],[],[]
    for arm,config in arms.items():
        v,t,s=(config[k] for k in ('variant','teacher_seed','student_seed'))
        model=make_model(device,**config);torch.save(cpu(model.state_dict()),out/('initial_'+arm+'.pt'))
        model.teacher.load_state_dict(states[t]);model.teacher.requires_grad_(False);model.eval()
        with torch.no_grad():keys,_=core.teacher_outputs(model,fit)
        scorer=[p for n,p in model.named_parameters() if not n.startswith(('teacher.','student.','auxiliary.'))]
        opt=torch.optim.AdamW([dict(params=list(model.student.parameters())+list(model.auxiliary.parameters()),weight_decay=.0001),dict(params=scorer,weight_decay=0.)],lr=.001,fused=True)
        order_gen=torch.Generator(device=device).manual_seed(prior.SEED+29)
        episode_gen=torch.Generator(device=device).manual_seed(prior.SEED+6731)
        logs=[]
        for epoch in range(33):
            sums={};norm_sum=0.;clip_count=0;steps=0
            lr=.001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
            opt.param_groups[0]['lr']=lr;opt.param_groups[1]['lr']=.1*lr
            if epoch:
                model.train();model.teacher.eval();order=torch.randperm(len(keys),generator=order_gen,device=device)
                for start in range(0,len(order),128):
                    idx=order[start:start+128];hidden=episode.hide(idx,episode_gen) if v in ('episodic','combined') else None
                    loss,parts=terms(model,fit,keys,idx,v,epoch,episode,hidden)
                    opt.zero_grad(set_to_none=True);loss.backward()
                    assert all(p.grad is None for p in model.teacher.parameters())
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    norm_sum+=float(norm);clip_count+=int(float(norm)>5);steps+=1;opt.step()
                    for k,z in parts.items():sums[k]=sums.get(k,0.)+len(idx)*float(z.detach())
            row=dict(epoch=epoch,lr=lr,alignment_weight=1.,reconstruction_weight=RECONSTRUCTION_WEIGHT if v in ('varpro','combined') else 0.,
                minibatch={k:z/len(keys) for k,z in sums.items()},full_fit=full_losses(model,fit,keys,v,epoch),
                gradient_probe=gradient_probe(model,fit,keys,probe,v,episode,epoch),
                mean_preclip_global_gradient_norm=norm_sum/max(1,steps),clipped_minibatch_fraction=clip_count/max(1,steps))
            logs.append(row)
            if epoch in SAVE_EPOCHS:
                assert cross.equal_state(cpu(model.teacher.state_dict()),states[t])
                save(out,model,opt,data,arm,config,epoch,rows,records,logs)
                emit('LOSSES',dict(arm=arm,**row))
            history.append(dict(arm=arm,**row));write(out/'logs'/(arm+'.json'),dict(arm=arm,config=config,epochs=logs))
            if epoch in SAVE_EPOCHS:write(out/'progress.json',dict(rows=rows,history=history))
        del model,opt
    reference=json.loads(Path('reports/student_auxiliary_20260928/results.json').read_text());anchors=[]
    for row in rows:
        if row['variant']!='baseline' or row['teacher_seed'] not in TEACHERS:continue
        old=next(z for z in reference['rows'] if all(z[k]==row[k] for k in ('variant','teacher_seed','student_seed','student_epoch')))
        score=max(abs(row[k]-old[k]) for k in ('hold_PD','tune_PD','temperature'));loss=abs(row['fit_reference_loss']-old['fit_reference_loss'])
        assert score<1e-7 and loss<1e-6,(row['config'],score,loss)
        anchors.append(dict(config=row['config'],score_error=score,reference_loss_error=loss))
    write(out/'anchor_verification.json',dict(verified=True,max_score_error=max([x['score_error'] for x in anchors]+[0.]),max_reference_loss_error=max([x['reference_loss_error'] for x in anchors]+[0.]),rows=anchors))
    write(out/'results.json',dict(rows=rows,history=history,primary=engine.summary(rows,32),secondary=engine.summary(rows,16),
        no_old_predictor_supervision=True,HOLD_used_for_checkpoint_selection=False))
    write(out/'model_manifest.json',dict(checkpoints=records,files_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}))
    emit('COMPLETE',engine.summary(rows,32)['summary'])


def verify(out):
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    manifest=json.loads((out/'model_manifest.json').read_text());results=json.loads((out/'results.json').read_text())
    for name,digest in manifest['files_sha256'].items():assert sha(out/name)==digest,name
    data=core.load_saved(out,device);fit=data[0];errors={}
    for path in sorted(out.glob('initial_*.pt')):
        arm=path.stem.removeprefix('initial_');row=next(r for r in results['rows'] if r['arm']==arm)
        config={k:row[k] for k in ('variant','teacher_seed','student_seed','anchor_dims')}
        model=make_model(device,**config);assert cross.equal_state(cpu(model.state_dict()),torch.load(path,map_location='cpu',weights_only=True))
    for rec in manifest['checkpoints']:
        payload=torch.load(out/rec['path'],map_location=device,weights_only=True);config=payload['config']
        model=make_model(device,**config);model.load_state_dict(payload['state_dict'])
        metrics,pred,keys=cross.evaluate(model,*data);metrics['fit_reference_loss']=metrics.pop('fit_loss')
        row=next(r for r in results['rows'] if r['config']==rec['config'])
        expected=np.load(out/'teachers'/'d128'/str(config['teacher_seed'])/'keys.npy')
        errors[rec['config']+'/keys']=float(np.abs(keys-expected).max())
        for k,v in metrics.items():errors[rec['config']+'/'+k]=abs(v-row[k])
        log=json.loads((out/'logs'/(row['arm']+'.json')).read_text())['epochs'][row['student_epoch']]
        for k,v in full_losses(model,fit,torch.tensor(keys,device=device),config['variant'],row['student_epoch']).items():errors[rec['config']+'/loss/'+k]=abs(v-log['full_fit'][k])
        diagnostic,(w,b)=decoder_diagnostic(model,fit)
        saved_decoder=torch.load(out/'readouts'/(rec['config']+'.pt'),map_location=device,weights_only=True)
        errors[rec['config']+'/decoder/weight']=float((w-saved_decoder['weight']).abs().max())
        errors[rec['config']+'/decoder/bias']=float((b-saved_decoder['bias']).abs().max())
        for k,v in diagnostic.items():
            if isinstance(v,(int,float)):errors[rec['config']+'/decoder/'+k]=abs(v-row['decoder_diagnostic'][k])
        for split in ('tune','hold'):
            with np.load(out/'predictions'/(row['config']+'_'+split+'.npz'),allow_pickle=False) as z:
                for k,v in pred[split].items():errors[rec['config']+'/'+split+'/'+k]=float(np.abs(v-z[k]).max())
    assert max(errors.values())<1e-6,max(errors.values())
    write(out/'runner_verification.json',dict(verified=True,fresh_process=True,fresh_initialization_verified=True,no_old_predictor_supervision=True,
        teacher_frozen_verified=True,loss_logs_verified=True,analytic_decoder_verified=True,model_count=len(manifest['checkpoints']),max_error=max(errors.values()),errors=errors))
    emit('VERIFIED',dict(models=len(manifest['checkpoints']),max_error=max(errors.values())))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('run','verify'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--variants',default=','.join(VARIANTS));p.add_argument('--teachers',default=','.join(map(str,TEACHERS)))
    a=p.parse_args()
    if a.command=='run':run(a.out,tuple(a.variants.split(',')),tuple(map(int,a.teachers.split(','))))
    else:verify(a.out)

if __name__=='__main__':main()
