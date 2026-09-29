"""Replace graph GenePT injection with one explicit student or scorer path."""
from __future__ import annotations
import argparse,json,math,shutil,socket,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments import direct_mil_metric_tuning as locked

exp=locked.exp
engine,core,prior,cross,base,fade=exp.engine,exp.core,exp.prior,exp.cross,exp.base,exp.fade
write,emit,sha,cpu=exp.write,exp.emit,exp.sha,exp.cpu
VARIANTS=('reference','no_text','concat','film','scorer')
EPOCHS=(0,16,32)
CODE=locked.CODE+[
    'src/rico/experiments/direct_mil_genept_replacement.py',
    '.github/workflows/direct-mil-genept-replacement.yml',
    'tools/publish_genept_replacement.py',
    'reports/direct_mil_genept_replacement_protocol_2026-09-28.md',
    'reports/direct_mil_genept_replacement_review_2026-09-28.md',
    'configs/frozen_direct_mil_fresh_metric_rate003_2026-09-28.json']


class ReplacementGraph(nn.Module):
    def __init__(self,original,variant):
        super().__init__()
        self.variant=variant
        self.student=original.student
        self.msg=original.msg
        self.alpha_logit=original.alpha_logit
        # There is deliberately no text_projection module in this graph.
        first=self.student.body[0]
        if variant=='concat':
            expanded=nn.Linear(first.in_features+64,first.out_features,device=first.weight.device)
            with torch.no_grad():
                expanded.weight.zero_();expanded.weight[:,:first.in_features].copy_(first.weight)
                expanded.bias.copy_(first.bias)
            self.student.body[0]=expanded
        if variant=='film':
            self.film=nn.Linear(64,2*self.student.proto.in_features,bias=False,device=first.weight.device)
            nn.init.zeros_(self.film.weight)

    def forward(self,x,graph,idx,*,use_text):
        seed=graph['seed'][idx];observed=graph['observed'][idx]
        root,child=seed[:,0],seed[:,1:5]
        grandchild=seed[:,5:].reshape(-1,4,4,64)
        a=torch.sigmoid(self.alpha_logit)
        child_msg=(graph['child_weight'][idx][...,None]*grandchild).sum(2)
        child_state=torch.where(observed[:,1:5,None],child,child+a*self.msg(child_msg-child))
        root_msg=(graph['root_weight'][idx][...,None]*child_state).sum(1)
        state=root+a*self.msg(root_msg-root)
        inputs=torch.cat((x[idx],state),1)
        if self.variant not in ('concat','film'):return self.student(inputs)
        text=graph['text'][idx,0] if use_text else torch.zeros_like(graph['text'][idx,0])
        if self.variant=='concat':return self.student(torch.cat((inputs,text),1))
        hidden=self.student.body(inputs)
        gamma,beta=self.film(text).chunk(2,dim=1)
        hidden=(1+gamma)*hidden+beta
        prototype=F.normalize(self.student.proto(hidden),dim=1)
        router=torch.softmax(self.student.weight(hidden),dim=1)
        return F.normalize(router*prototype,dim=1)


class ReplacementModel(nn.Module):
    def __init__(self,original,variant,student_seed):
        super().__init__();self.variant=variant
        # Retain parameter registration order for exact baseline clip/Adam parity.
        self.log_temperature=original.log_temperature;self.matrix=original.matrix
        self.register_buffer('identity_matrix',original.identity_matrix)
        self.teacher=original.teacher;self.student=original.student;self.auxiliary=original.auxiliary
        devices=[torch.cuda.current_device()] if self.matrix.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(student_seed+3191)
            if variant!='reference':self.student=ReplacementGraph(self.student,variant)
            if variant=='scorer':
                self.text_metric=nn.Linear(64,192,bias=False,device=self.matrix.device)
                nn.init.zeros_(self.text_metric.weight)

    def projection(self):return self.matrix

    def proximity(self):return (self.matrix.T@self.matrix-self.identity_matrix).square().sum()/192

    def text_penalty(self):
        return self.text_metric.weight.square().sum()/192 if self.variant=='scorer' else self.matrix.new_zeros(())

    def embed(self,response,family,text=None):
        u=torch.cat((F.normalize(response,dim=1),F.normalize(family,dim=1)),dim=1)
        value=F.linear(u,self.matrix)
        if self.variant=='scorer':
            assert text is not None and text.shape==(len(response),64)
            value=value+self.text_metric(text)
        return F.normalize(value,dim=1)

    def retrieve(self,query,family,keys,donor_family,memory,self_idx=None,*,query_text=None,donor_text=None,hidden=None):
        q,k=self.embed(query,family,query_text),self.embed(keys,donor_family,donor_text)
        logits=(q@k.T)/self.log_temperature.exp()
        if hidden is not None:logits=logits.masked_fill(hidden[None],-torch.inf)
        if self_idx is not None:logits=logits.scatter(1,self_idx[:,None],-torch.inf)
        weights=logits.softmax(1)
        return weights@memory,weights

    def query(self,features,graph):
        return self.student(features,graph,torch.arange(len(features),device=features.device),use_text=True)


def make_model(device,variant,teacher_seed,student_seed,anchor_dims=128):
    assert variant in VARIANTS
    original=locked.make_model(device,'matrix_lr003',teacher_seed,student_seed,anchor_dims)
    return ReplacementModel(original,variant,student_seed)


def optimizer(model):
    metric=[model.matrix]+(list(model.text_metric.parameters()) if model.variant=='scorer' else [])
    return torch.optim.AdamW([
        dict(params=list(model.student.parameters())+list(model.auxiliary.parameters()),lr=.001,weight_decay=.0001),
        dict(params=metric,lr=.00003,weight_decay=0.),
        dict(params=[model.log_temperature],lr=.0001,weight_decay=0.)],fused=True)


def retrieve(model,fit,keys,q,idx,hidden=None,*,memory=None):
    x=fit['features'];text=fit['graph']['text'][:,0]
    return model.retrieve(q,x[idx,:64],keys,x[:,:64],fit['memory'] if memory is None else memory,idx,
        query_text=text[idx],donor_text=text,hidden=hidden)


def terms(model,fit,keys,idx,epoch,episode=None,hidden=None):
    q=exp.student_query(model,fit,idx,episode,hidden)
    pred,_=retrieve(model,fit,keys,q,idx,hidden)
    coefficient=F.mse_loss(pred,fit['memory'][idx]);corr=1-base.rowcorr_t(pred,fit['memory'][idx]).mean()
    align=1-F.cosine_similarity(q,keys[idx],dim=1).mean();geometry=.1*model.proximity()
    total=sum((coefficient,.2*corr,align,geometry))
    mse,penalty,_,_=exp.varpro(model,fit);total=total+.1*(mse+penalty)
    text_reg=.1*model.text_penalty()
    if model.variant=='scorer':total=total+text_reg
    return total,dict(retrieval_coefficient=coefficient,retrieval_correlation_raw=corr,retrieval_correlation_weighted=.2*corr,
        alignment_raw=align,alignment_weighted=align,reconstruction_raw=mse,reconstruction_weighted=.1*mse,
        decoder_ridge_raw=penalty,decoder_ridge_weighted=.1*penalty,metric_regularization=geometry,
        text_regularization=text_reg,total=total)


@torch.no_grad()
def full_losses(model,fit,keys,epoch):
    model.eval();idx=torch.arange(len(keys),device=keys.device)
    return {k:float(v) for k,v in terms(model,fit,keys,idx,epoch)[1].items()}


def text_parameters(model):
    if model.variant=='reference':return [model.student.text_projection.weight]
    if model.variant=='concat':return [model.student.student.body[0].weight]
    if model.variant=='film':return [model.student.film.weight]
    if model.variant=='scorer':return [model.text_metric.weight]
    return []


def text_gradient_norm(model,gradient):
    if gradient is None:return 0.
    if model.variant=='concat':gradient=gradient[:,-64:]
    return float(gradient.norm())


def diagnostics(model,fit,keys,idx,episode,epoch):
    model.eval();hidden=episode.hide(idx,torch.Generator(device=idx.device).manual_seed(prior.SEED+7441))
    _,p=terms(model,fit,keys,idx,epoch,episode,hidden)
    objectives=dict(response=p['retrieval_coefficient']+p['retrieval_correlation_weighted'],
        alignment=p['alignment_raw'],reconstruction=p['reconstruction_weighted']+p['decoder_ridge_weighted'],text_regularization=p['text_regularization'])
    params=text_parameters(model);grad={}
    for name,loss in objectives.items():
        gg=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True) if params and loss.requires_grad else [None]
        grad[name]=text_gradient_norm(model,gg[0])
    with torch.no_grad():
        tp=params[0][:,-64:] if model.variant=='concat' else (params[0] if params else model.matrix.new_zeros(1))
        q=exp.student_query(model,fit,idx,episode,hidden);_,weights=retrieve(model,fit,keys,q,idx,hidden)
        singular=torch.linalg.svdvals(model.matrix.double())
        return dict(text_gradient_norms=grad,text_parameter_norm=float(tp.norm()),temperature=float(model.log_temperature.exp()),
            metric_gram_penalty=float(p['metric_regularization']),text_penalty=float(p['text_regularization']),
            matrix_identity_distance=float((model.matrix-model.identity_matrix).norm()),
            singular_min=float(singular[-1]),singular_max=float(singular[0]),
            masked_effective_donors=float((-(weights*weights.clamp_min(1e-30).log()).sum(1)).exp().mean()),
            hidden_donor_weight_max=float(weights[:,hidden].abs().max()))


@torch.no_grad()
def evaluate(model,fit,context,graph,truth,shifts,decoder):
    model.eval();keys,_=core.teacher_outputs(model,fit);metrics={};predictions={}
    for split in ('tune','hold'):
        x=context['features'][split];q=model.query(x,graph[split])
        coeff,weights=model.retrieve(q,x[:,:64],keys,fit['features'][:,:64],fit['memory'],
            query_text=graph[split]['text'][:,0],donor_text=fit['graph']['text'][:,0])
        coeff=coeff.cpu().numpy();gene=np.asarray(core.GAIN*(coeff@decoder.T)+shifts[split],np.float32)
        metrics[split+'_PD']=float(core.pearson_delta(gene,truth[split]))
        metrics[split+'_effective_donors']=float((-(weights*weights.clamp_min(1e-30).log()).sum(1)).exp().mean())
        predictions[split]=dict(coefficients=coeff,gene_delta=gene,query=q.cpu().numpy(),weights=weights.cpu().numpy())
    parts=full_losses(model,fit,keys,0)
    metrics.update(temperature=float(model.log_temperature.exp()),fit_student_coeff=parts['retrieval_coefficient'],
        fit_student_corr=parts['retrieval_correlation_weighted'],fit_alignment=parts['alignment_raw'],
        fit_metric_geometry_penalty=parts['metric_regularization'],metric_geometry_deviation=float(model.proximity().sqrt()))
    metrics['fit_reference_loss']=sum(metrics[k] for k in ('fit_student_coeff','fit_student_corr','fit_alignment','fit_metric_geometry_penalty'))
    assert all(math.isfinite(v) for v in metrics.values())
    return metrics,predictions,keys.cpu().numpy()


def preflight(fit,context,episode,device):
    checks=exp.preflight(fit,context,episode,device)
    old=locked.make_model(device,'matrix_lr003',123460,123460);new=make_model(device,'reference',123460,123460)
    assert cross.equal_state(old.state_dict(),new.state_dict())
    for m in (old,new):m.teacher.requires_grad_(False);m.eval()
    with torch.no_grad():keys,_=core.teacher_outputs(old,fit)
    idx=torch.arange(128,device=device);hidden=episode.hide(idx,torch.Generator(device=device).manual_seed(8317))
    a,_=locked.terms(old,fit,keys,idx,'matrix_lr003',1,episode,hidden);b,_=terms(new,fit,keys,idx,1,episode,hidden)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    opts=[locked.optimizer(old,'matrix_lr003'),optimizer(new)]
    a.backward();b.backward()
    for m,opt in zip((old,new),opts):torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
    assert cross.equal_state(old.state_dict(),new.state_dict())
    checks['locked_baseline_one_step_exact']=True;checks['arms']={}
    original=make_model(device,'reference',123460,123460).eval()
    with torch.no_grad():q0=original.query(fit['features'],fit['graph']);c0,_=retrieve(original,fit,keys,q0[idx],idx)
    for variant in VARIANTS:
        model=make_model(device,variant,123460,123460);model.teacher.requires_grad_(False);model.eval()
        with torch.no_grad():
            q=model.query(fit['features'],fit['graph']);c,_=retrieve(model,fit,keys,q[idx],idx)
            torch.testing.assert_close(c,c0,atol=2e-7,rtol=0)
        if variant!='reference':assert not any('text_projection' in n for n,_ in model.named_parameters())
        opt=optimizer(model);norms=[]
        for step in range(2):
            loss,_=terms(model,fit,keys,idx,1,episode,hidden);opt.zero_grad(set_to_none=True);loss.backward()
            assert all(p.grad is None for p in model.teacher.parameters())
            pp=text_parameters(model);norms.append(text_gradient_norm(model,pp[0].grad) if pp else 0.)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
        if variant!='no_text':assert norms[-1]>0,(variant,norms)
        # Poison hidden responses across graph seeding, clamping and retrieval.
        poison=episode.values.clone();poison[hidden]+=91.
        g=episode.build(fit,idx,hidden);bad=episode.build(fit,idx,hidden,values=poison)
        assert torch.equal(g['seed'],bad['seed'])
        with torch.no_grad():
            qa=exp.student_query(model,fit,idx,episode,hidden)
            ca,weights=retrieve(model,fit,keys,qa,idx,hidden)
            bad_c=fit['memory'].clone();bad_c[hidden]+=77.
            cb,_=retrieve(model,fit,keys,qa,idx,hidden,memory=bad_c)
            assert torch.equal(ca,cb) and float(weights[:,hidden].abs().max())==0
            # New paths use only root text. Alter all other node texts.
            changed=dict(fit['graph']);changed['text']=fit['graph']['text'].clone();changed['text'][:,1:]+=13.
            if variant!='reference':assert torch.equal(model.query(fit['features'],changed),model.query(fit['features'],fit['graph']))
            if variant in ('no_text','scorer'):
                changed['text'][:,0]+=13.
                assert torch.equal(model.query(fit['features'],changed),model.query(fit['features'],fit['graph']))
        if variant=='scorer':
            qt=model.embed(qa,fit['features'][idx,:64],fit['graph']['text'][idx,0])
            kt=model.embed(keys,fit['features'][:,:64],fit['graph']['text'][:,0])
            loss=(qt@kt.T).square().mean()
            gq,gk=torch.autograd.grad(loss,(qt,kt));assert float(gq.norm())>0 and float(gk.norm())>0
        checks['arms'][variant]=dict(text_gradient_first_two_steps=norms,teacher_gradient_absent=True,
            old_graph_text_absent=variant!='reference',hidden_response_poison_error=0.,root_only_text_verified=variant!='reference')
    return checks


def summary(rows,epoch):
    chosen=[r for r in rows if r['student_epoch']==epoch];base_rows={(r['teacher_seed'],r['student_seed']):r for r in chosen if r['variant']=='reference'}
    out={}
    for v in sorted({r['variant'] for r in chosen}):
        rr=[r for r in chosen if r['variant']==v];delta=[r['hold_PD']-base_rows[r['teacher_seed'],r['student_seed']]['hold_PD'] for r in rr]
        out[v]=dict(n=len(rr),mean_HOLD=float(np.mean([r['hold_PD'] for r in rr])),mean_TUNE=float(np.mean([r['tune_PD'] for r in rr])),
            mean_HOLD_change=float(np.mean(delta)),HOLD_wins=sum(d>0 for d in delta),worst_HOLD=min(r['hold_PD'] for r in rr))
    return dict(student_epoch=epoch,rows=chosen,summary=out)


def save(out,model,opt,data,arm,config,epoch,rows,records,log):
    name=f'{arm}_student{epoch}';path='checkpoints/'+name+'.pt'
    torch.save(dict(state_dict=cpu(model.state_dict()),optimizer=cpu(opt.state_dict()),config=config,student_epoch=epoch),out/path)
    metrics,predictions,keys=evaluate(model,*data)
    np.testing.assert_array_equal(keys,np.load(out/'teachers'/'d128'/str(config['teacher_seed'])/'keys.npy'))
    for split,values in predictions.items():np.savez_compressed(out/'predictions'/(name+'_'+split+'.npz'),**values)
    diagnostic,(w,b)=exp.decoder_diagnostic(model,data[0]);log['decoder_diagnostic']=diagnostic
    torch.save(dict(weight=cpu(w),bias=cpu(b),ridge=exp.RIDGE),out/'readouts'/(name+'.pt'))
    row=dict(config=name,arm=arm,student_epoch=epoch,active_models=1,**config,**metrics,decoder_diagnostic=diagnostic)
    rows.append(row);records.append(dict(config=name,path=path,sha256=sha(out/path)));emit('CHECKPOINT',row)


def reference_rows():
    paths=['reports/metric_tuning_20260928/results.json','reports/metric_rate_confirm_20260928/results.json']
    return [r for path in paths for r in json.loads(Path(path).read_text())['rows'] if r['variant']=='matrix_lr003']


def run(out,teachers,variants):
    exp.RIDGE=.01;out.mkdir(parents=True,exist_ok=False)
    for name in ('teachers','checkpoints','predictions','logs','readouts'):(out/name).mkdir()
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    data=prior.load_inputs(out,device);fit,context=data[:2];episode=exp.EpisodeGraph(fit,context,out)
    assert fit['features'].shape[1]==176 and fit['graph']['text'].shape[-1]==64
    coordinates,target=fade.response_targets(fit,out)
    checks=preflight(fit,context,episode,device);write(out/'preflight.json',checks);emit('PREFLIGHT',checks)
    arms={f'{v}_t{t}_s{s}':dict(variant=v,teacher_seed=t,student_seed=s,anchor_dims=128) for v in variants for t in teachers for s in (123460,123461)}
    write(out/'protocol.json',dict(arms=arms,expected_saved_checkpoints=len(arms)*len(EPOCHS),save_epochs=EPOCHS,
        teacher_epochs=15,student_epochs=32,primary_endpoint=32,secondary_endpoint=16,variants=list(variants),teacher_seeds=list(teachers),
        teacher_anchor='Full128 weight1 through5; fade to.1 at15; teacher frozen during student training',
        genept='Same fixed FIT-PCA standardized GenePT64; zero for missing text; no pretrained predictor targets',
        paths=dict(reference='Existing additive graph-node projection',no_text='No text path',concat='Root GenePT64 appended after graph, before student first Linear',
            film='Root GenePT64 produces gamma/beta on final student hidden state; bias-free linear',scorer='Shared e(u,t)=normalize(Wu+At), query and donor root text; no graph/student text'),
        replacement_contract='Old graph text_projection module absent from no_text/concat/film/scorer; neighboring node text never consumed by replacement graph',
        student_lr='1e-3 epochs1-8;3e-4 epochs9-16;1e-4 epochs17-32',matrix_lr_ratio=.03,temperature_lr_ratio=.1,
        metric_regularization='.1*||W.T W-I||F^2/192 unchanged; scorer-only added text map .1*||A||F^2/192',
        scorer_text_lr='Same .03 ratio as W; zero optimizer weight decay',student_text_lr='Same student schedule/weight_decay1e-4',
        new_paths_initialization='Zero added concat columns, FiLM map or scorer map; common original parameters matched',
        alignment_weight=1.,reconstruction=dict(ridge=.01,weight=.1,training_only=True),donor_withholding=.2,
        training_splits=['fit'],old_predictor_supervision=False,ensembles=False,joint_updates=0,
        HOLD_used_for_development=True,HOLD_used_for_checkpoint_selection=False,
        confirmation_gate='Four-pair mean HOLD gain>=.0002, >=3/4 paired wins and worst HOLD decline<=.0001, then same fixed endpoint on third teacher/two student seeds',
        host=socket.gethostname(),torch=torch.__version__,gpu=torch.cuda.get_device_name()))
    states={}
    for t in teachers:
        model=make_model(device,'reference',t,123460);states[t]=engine.train_teacher(model,fit,target,coordinates,out/'teachers'/'d128'/str(t),t,128);del model
    probe=torch.randperm(len(fit['memory']),generator=torch.Generator().manual_seed(prior.SEED+8701))[:128].to(device)
    write(out/'gradient_probe.json',dict(indices=probe.cpu().tolist(),scope='Actual weighted losses into the sole text path; fixed masked FIT128; no updates'))
    rows,records,anchors=[],[],[]
    for arm,config in arms.items():
        started=time.monotonic();model=make_model(device,**config);torch.save(cpu(model.state_dict()),out/('initial_'+arm+'.pt'))
        model.teacher.load_state_dict(states[config['teacher_seed']]);model.teacher.requires_grad_(False);model.eval()
        with torch.no_grad():keys,_=core.teacher_outputs(model,fit)
        opt=optimizer(model);order_gen=torch.Generator(device=device).manual_seed(prior.SEED+29);episode_gen=torch.Generator(device=device).manual_seed(prior.SEED+6731);logs=[]
        for epoch in range(33):
            lr=.001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
            for group,mult in zip(opt.param_groups,(1.,.03,.1)):group['lr']=lr*mult
            sums={};norm_sum=0.;clips=0;steps=0
            if epoch:
                model.train();model.teacher.eval();order=torch.randperm(len(keys),generator=order_gen,device=device)
                for start in range(0,len(order),128):
                    idx=order[start:start+128];hidden=episode.hide(idx,episode_gen)
                    loss,p=terms(model,fit,keys,idx,epoch,episode,hidden)
                    opt.zero_grad(set_to_none=True);loss.backward();assert all(v.grad is None for v in model.teacher.parameters())
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    norm_sum+=float(norm);clips+=int(float(norm)>5);steps+=1;opt.step()
                    for k,z in p.items():sums[k]=sums.get(k,0.)+len(idx)*float(z.detach())
            log=dict(epoch=epoch,lr=lr,matrix_lr=.03*lr,temperature_lr=.1*lr,
                minibatch={k:z/len(keys) for k,z in sums.items()},full_fit=full_losses(model,fit,keys,epoch),
                text_and_metric=diagnostics(model,fit,keys,probe,episode,epoch),
                mean_preclip_global_gradient_norm=norm_sum/max(1,steps),clipped_minibatch_fraction=clips/max(1,steps))
            logs.append(log)
            if epoch in EPOCHS:
                assert cross.equal_state(cpu(model.teacher.state_dict()),states[config['teacher_seed']])
                save(out,model,opt,data,arm,config,epoch,rows,records,log)
                if config['variant']=='reference':
                    previous=next(r for r in reference_rows() if all(r[k]==config[k] for k in ('teacher_seed','student_seed')) and r['student_epoch']==epoch)
                    actual=rows[-1];err=max(abs(actual[k]-previous[k]) for k in ('hold_PD','tune_PD','temperature'));le=abs(actual['fit_reference_loss']-previous['fit_reference_loss'])
                    assert err<1e-7 and le<1e-6,(arm,epoch,err,le)
                    anchors.append(dict(config=actual['config'],score_error=err,reference_loss_error=le))
                write(out/'progress.json',dict(rows=rows))
            write(out/'logs'/(arm+'.json'),dict(arm=arm,config=config,epochs=logs))
        emit('ARM_COMPLETE',dict(arm=arm,seconds=time.monotonic()-started,HOLD=rows[-1]['hold_PD'],TUNE=rows[-1]['tune_PD']));del model,opt
    assert anchors
    write(out/'anchor_verification.json',dict(verified=True,max_score_error=max(x['score_error'] for x in anchors),max_reference_loss_error=max(x['reference_loss_error'] for x in anchors),rows=anchors))
    write(out/'results.json',dict(rows=rows,primary=summary(rows,32),secondary=summary(rows,16),no_old_predictor_supervision=True,HOLD_used_for_checkpoint_selection=False))
    for name in CODE:
        path=out/'code'/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,path)
    write(out/'model_manifest.json',dict(checkpoints=records,files_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}))
    emit('COMPLETE',summary(rows,32)['summary'])


def verify(out):
    exp.RIDGE=.01;torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    manifest=json.loads((out/'model_manifest.json').read_text());result=json.loads((out/'results.json').read_text())
    for name,digest in manifest['files_sha256'].items():assert sha(out/name)==digest,name
    data=core.load_saved(out,device);fit,context=data[:2];episode=exp.EpisodeGraph(fit,context,out,load=True)
    probe=torch.tensor(json.loads((out/'gradient_probe.json').read_text())['indices'],device=device);errors={}
    def compare(name,a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys(),name
            for k in a:compare(name+'/'+k,a[k],b[k])
        elif a is None:assert b is None,name
        elif isinstance(a,str):assert a==b,name
        else:errors[name]=float(np.abs(np.asarray(a)-np.asarray(b)).max())
    for arm,cfg in json.loads((out/'protocol.json').read_text())['arms'].items():
        fresh=make_model(device,**cfg);assert cross.equal_state(cpu(fresh.state_dict()),torch.load(out/('initial_'+arm+'.pt'),map_location='cpu',weights_only=True));del fresh
    for rec in manifest['checkpoints']:
        payload=torch.load(out/rec['path'],map_location=device,weights_only=True);cfg=payload['config'];model=make_model(device,**cfg);model.load_state_dict(payload['state_dict']);model.teacher.requires_grad_(False);model.eval()
        metrics,pred,keys=evaluate(model,*data);row=next(r for r in result['rows'] if r['config']==rec['config'])
        teacher=torch.load(out/'teachers'/'d128'/str(cfg['teacher_seed'])/'epoch15.pt',map_location='cpu',weights_only=True)['state_dict']
        assert cross.equal_state(cpu(model.teacher.state_dict()),teacher)
        compare(rec['config']+'/keys',keys,np.load(out/'teachers'/'d128'/str(cfg['teacher_seed'])/'keys.npy'))
        for k,v in metrics.items():compare(rec['config']+'/'+k,v,row[k])
        log=json.loads((out/'logs'/(row['arm']+'.json')).read_text())['epochs'][row['student_epoch']]
        compare(rec['config']+'/full_loss',full_losses(model,fit,torch.tensor(keys,device=device),row['student_epoch']),log['full_fit'])
        compare(rec['config']+'/diagnostics',diagnostics(model,fit,torch.tensor(keys,device=device),probe,episode,row['student_epoch']),log['text_and_metric'])
        diagnostic,(w,b)=exp.decoder_diagnostic(model,fit);saved=torch.load(out/'readouts'/(rec['config']+'.pt'),map_location=device,weights_only=True)
        compare(rec['config']+'/decoder_weight',cpu(w).numpy(),cpu(saved['weight']).numpy());compare(rec['config']+'/decoder_bias',cpu(b).numpy(),cpu(saved['bias']).numpy())
        compare(rec['config']+'/decoder_diagnostic',diagnostic,row['decoder_diagnostic'])
        for split in ('tune','hold'):
            with np.load(out/'predictions'/(rec['config']+'_'+split+'.npz')) as z:
                for k,v in pred[split].items():compare(rec['config']+'/'+split+'/'+k,v,z[k])
    assert max(errors.values())<1e-6,max(errors.values())
    write(out/'runner_verification.json',dict(verified=True,fresh_process=True,fresh_initialization_verified=True,no_old_predictor_supervision=True,
        teacher_frozen_verified=True,loss_logs_verified=True,analytic_decoder_verified=True,metric_diagnostics_verified=True,
        model_count=len(manifest['checkpoints']),max_error=max(errors.values()),errors=errors))
    emit('VERIFIED',dict(models=len(manifest['checkpoints']),max_error=max(errors.values())))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','verify'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--teachers',default='123460,123461');p.add_argument('--variants',default=','.join(VARIANTS));a=p.parse_args()
    if a.command=='run':
        variants=tuple(a.variants.split(','));assert variants[0]=='reference' and set(variants)<=set(VARIANTS)
        run(a.out,tuple(map(int,a.teachers.split(','))),variants)
    else:verify(a.out)

if __name__=='__main__':main()
