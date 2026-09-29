"""GenePT-conditioned relative neighbor weights on the unchanged spectral graph."""
from __future__ import annotations
import argparse,json,math,shutil,socket,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments import direct_mil_genept_replacement as previous

locked,exp=previous.locked,previous.exp
engine,core,prior,cross,base,fade=previous.engine,previous.core,previous.prior,previous.cross,previous.base,previous.fade
write,emit,sha,cpu=previous.write,previous.emit,previous.sha,previous.cpu
terms,optimizer,retrieve,full_losses,evaluate,save=previous.terms,previous.optimizer,previous.retrieve,previous.full_losses,previous.evaluate,previous.save
VARIANTS=('reference','no_text','neighbor')
EPOCHS=(0,16,32)
CODE=previous.CODE+[
    'src/rico/experiments/direct_mil_genept_neighbor.py',
    '.github/workflows/direct-mil-genept-neighbor.yml',
    'tools/publish_genept_neighbor.py',
    'reports/direct_mil_genept_neighbor_protocol_2026-09-28.md',
    'reports/direct_mil_genept_neighbor_review_2026-09-28.md']


class NeighborGraph(nn.Module):
    def __init__(self,original,student_seed):
        super().__init__()
        self.student=original.student;self.msg=original.msg;self.alpha_logit=original.alpha_logit
        device=self.alpha_logit.device;devices=[torch.cuda.current_device()] if device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(student_seed+4501)
            self.score_node=nn.Linear(112,32,bias=False,device=device)
            self.score_query=nn.Linear(64,32,bias=False,device=device)
            self.score_output=nn.Linear(32,1,bias=False,device=device)
            nn.init.zeros_(self.score_output.weight)

    def edge_weights(self,graph,idx,use_text=True):
        # The same ROOT perturbation conditions both levels, not each receiver's text.
        text=graph['text'][idx,0] if use_text else torch.zeros_like(graph['text'][idx,0])
        structural=graph['node_structure'][idx,1:]
        logits=self.score_output(torch.tanh(self.score_node(structural)+self.score_query(text)[:,None])).squeeze(-1)
        root=logits[:,:4];child=logits[:,4:].reshape(-1,4,4)
        def tilt(prior_weight,score):
            tilted=prior_weight*torch.exp(score-score.max(-1,keepdim=True).values)
            # Preserve zero edges, all-zero rows, and the exact original row mass.
            # At zero score tilted == prior_weight and the multiplier is exactly 1.
            return tilted*(prior_weight.sum(-1,keepdim=True)/tilted.sum(-1,keepdim=True).clamp_min(1e-30))
        return tilt(graph['root_weight'][idx],root),tilt(graph['child_weight'][idx],child)

    def forward(self,x,graph,idx,*,use_text):
        seed=graph['seed'][idx];observed=graph['observed'][idx]
        root,child=seed[:,0],seed[:,1:5];grandchild=seed[:,5:].reshape(-1,4,4,64)
        rw,cw=self.edge_weights(graph,idx,use_text)
        a=torch.sigmoid(self.alpha_logit)
        child_msg=(cw[...,None]*grandchild).sum(2)
        child_state=torch.where(observed[:,1:5,None],child,child+a*self.msg(child_msg-child))
        root_msg=(rw[...,None]*child_state).sum(1)
        state=root+a*self.msg(root_msg-root)
        return self.student(torch.cat((x[idx],state),1))


def make_model(device,variant,teacher_seed,student_seed,anchor_dims=128):
    assert variant in VARIANTS
    model=previous.make_model(device,'no_text' if variant=='neighbor' else variant,teacher_seed,student_seed,anchor_dims)
    if variant=='neighbor':model.student=NeighborGraph(model.student,student_seed);model.variant=variant
    return model


def attach_structure(data,out,*,load=False):
    """Use existing input PPI112, ordered by pinned topology; read no response labels."""
    fit,context,graph=data[:3];device=fit['features'].device
    if load:
        saved=torch.load(out/'neighbor_structures.pt',map_location=device,weights_only=True);nodes=saved['nodes']
    else:
        entry=json.loads((out/'input_manifest.json').read_text())['files']['graph_topology_and_donors']
        topology=Path(entry['path']);assert sha(topology)==entry['sha256']
        with np.load(topology,allow_pickle=False) as z:nodes={s:torch.tensor(z['nodes_'+s],device=device) for s in ('fit','tune','hold')}
    roots=torch.cat([nodes[s][:,0] for s in nodes]);n=int(roots.max())+1
    assert len(roots)==n and len(roots.unique())==n
    structure=torch.empty(n,112,device=device)
    for s in nodes:
        features=context['features'][s];assert features.shape[1]==176
        structure[nodes[s][:,0]]=F.normalize(features[:,64:],dim=1)
    assert torch.isfinite(structure).all()
    computed={s:structure[nodes[s]] for s in nodes}
    if load:
        for s in nodes:torch.testing.assert_close(computed[s],saved['structure'][s],atol=0,rtol=0)
    else:
        torch.save(cpu(dict(nodes=nodes,structure=computed)),out/'neighbor_structures.pt')
        write(out/'neighbor_structure_provenance.json',dict(source='Existing context.features[:,64:176], PPI112 input; per-row L2 normalization only',
            node_mapping='Pinned graph_topology_and_donors nodes and root order',graph_topology_changed=False,
            graph_message_values_changed=False,response_labels_used=False,number_of_nodes=n,dimensions=112,
            missing_or_zero_structure_rows=int((structure.norm(dim=1)==0).sum()),
            graph='Original spectral-PPI top4, two hops; descriptor use does not rebuild topology'))
    for s in nodes:graph[s]['node_structure']=computed[s]
    fit['graph']['node_structure']=computed['fit']


def text_parameters(model):
    if model.variant=='neighbor':return list(model.student.score_node.parameters())+list(model.student.score_query.parameters())+list(model.student.score_output.parameters())
    return previous.text_parameters(model)


def norm(grads):return math.sqrt(sum(float(g.square().sum()) for g in grads if g is not None))


@torch.no_grad()
def routing_diagnostic(model,graph,idx):
    if model.variant!='neighbor':return {}
    rw,cw=model.student.edge_weights(graph,idx)
    changed=dict(graph);changed['text']=graph['text'].clone()
    changed['text'][:,0]=graph['text'][:,0].roll(1,0)
    sr,sc=model.student.edge_weights(changed,idx)
    zr,zc=model.student.edge_weights(graph,idx,False)
    result={}
    for label,w,p,sw,zw in [('root',rw,graph['root_weight'][idx],sr,zr),('child',cw,graph['child_weight'][idx],sc,zc)]:
        active=p.sum(-1)>0
        prob=w/w.sum(-1,keepdim=True).clamp_min(1e-30);prior_prob=p/p.sum(-1,keepdim=True).clamp_min(1e-30)
        entropy=-(prob*prob.clamp_min(1e-30).log()).sum(-1)
        result[label]=dict(kl_from_prior=float((prob*(prob.clamp_min(1e-30).log()-prior_prob.clamp_min(1e-30).log())).sum(-1)[active].mean()),
            effective_neighbors=float(entropy[active].exp().mean()),maximum_weight=float(prob.max()),
            total_variation_from_prior=float((prob-prior_prob).abs().sum(-1)[active].mean()/2),
            shuffled_text_weight_mae=float((w-sw).abs().mean()),zero_text_weight_mae=float((w-zw).abs().mean()),
            mass_error=float((w.sum(-1)-p.sum(-1)).abs().max()),zero_edge_violation=float(w[p==0].abs().max()) if (p==0).any() else 0.)
    return result


def diagnostics(model,fit,keys,idx,episode,epoch):
    model.eval();hidden=episode.hide(idx,torch.Generator(device=idx.device).manual_seed(prior.SEED+7441))
    _,p=terms(model,fit,keys,idx,epoch,episode,hidden)
    objectives=dict(response=p['retrieval_coefficient']+p['retrieval_correlation_weighted'],alignment=p['alignment_raw'],
        reconstruction=p['reconstruction_weighted']+p['decoder_ridge_weighted'])
    params=text_parameters(model);grad={};query_grad={}
    for name,loss in objectives.items():
        gg=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True) if params else []
        grad[name]=norm(gg);query_grad[name]=norm(gg[1:2]) if model.variant=='neighbor' else 0.
    with torch.no_grad():
        q=exp.student_query(model,fit,idx,episode,hidden);_,weights=retrieve(model,fit,keys,q,idx,hidden)
        singular=torch.linalg.svdvals(model.matrix.double())
        return dict(text_gradient_norms=grad,query_text_branch_gradient_norms=query_grad,text_parameter_norm=norm(params),
            temperature=float(model.log_temperature.exp()),metric_gram_penalty=float(p['metric_regularization']),
            matrix_identity_distance=float((model.matrix-model.identity_matrix).norm()),singular_min=float(singular[-1]),singular_max=float(singular[0]),
            masked_effective_donors=float((-(weights*weights.clamp_min(1e-30).log()).sum(1)).exp().mean()),
            hidden_donor_weight_max=float(weights[:,hidden].abs().max()),routing=routing_diagnostic(model,fit['graph'],idx))


@torch.no_grad()
def counterfactual(model,data):
    if model.variant!='neighbor':return {}
    fit,context,graph,truth,shifts,decoder=data;keys,_=core.teacher_outputs(model,fit);result={}
    for split in ('tune','hold'):
        x=context['features'][split];g=graph[split];predictions={};scores={}
        for mode in ('correct','zero','shuffled'):
            changed=dict(g);changed['text']=g['text'].clone()
            if mode=='zero':changed['text'][:,0]=0
            if mode=='shuffled':changed['text'][:,0]=g['text'][:,0].roll(1,0)
            q=model.query(x,changed);c,_=model.retrieve(q,x[:,:64],keys,fit['features'][:,:64],fit['memory'])
            gene=np.asarray(core.GAIN*(c.cpu().numpy()@decoder.T)+shifts[split],np.float32)
            predictions[mode]=gene;scores[mode]=float(core.pearson_delta(gene,truth[split]))
        result[split]=dict(PD=scores,shuffled_prediction_rmse=float(np.sqrt(np.mean((predictions['correct']-predictions['shuffled'])**2))),
            correct_minus_shuffled=scores['correct']-scores['shuffled'],correct_minus_zero=scores['correct']-scores['zero'])
    return result


def preflight(fit,context,episode,device):
    checks=exp.preflight(fit,context,episode,device)
    idx=torch.arange(128,device=device);hidden=episode.hide(idx,torch.Generator(device=device).manual_seed(8317))
    a=previous.make_model(device,'reference',123460,123460);b=make_model(device,'reference',123460,123460)
    assert cross.equal_state(a.state_dict(),b.state_dict())
    for m in (a,b):m.teacher.requires_grad_(False);m.eval()
    with torch.no_grad():keys,_=core.teacher_outputs(a,fit)
    opts=[optimizer(a),optimizer(b)]
    for m,o in zip((a,b),opts):
        loss,_=terms(m,fit,keys,idx,1,episode,hidden);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);o.step()
    assert cross.equal_state(a.state_dict(),b.state_dict());checks['locked_baseline_one_step_exact']=True
    checks['arms']={}
    original=make_model(device,'reference',123460,123460).eval()
    with torch.no_grad():q0=original.query(fit['features'],fit['graph']);c0,_=retrieve(original,fit,keys,q0[idx],idx)
    for variant in VARIANTS:
        model=make_model(device,variant,123460,123460);model.teacher.requires_grad_(False);model.eval()
        with torch.no_grad():
            q=model.query(fit['features'],fit['graph']);c,_=retrieve(model,fit,keys,q[idx],idx)
            torch.testing.assert_close(c,c0,atol=2e-7,rtol=0)
            if variant=='neighbor':
                rw,cw=model.student.edge_weights(fit['graph'],idx)
                assert torch.equal(rw,fit['graph']['root_weight'][idx]) and torch.equal(cw,fit['graph']['child_weight'][idx])
        if variant!='reference':assert not any('text_projection' in n for n,_ in model.named_parameters())
        opt=optimizer(model);norms=[];query_norms=[]
        for step in range(4):
            loss,_=terms(model,fit,keys,idx,1,episode,hidden);opt.zero_grad(set_to_none=True);loss.backward()
            assert all(p.grad is None for p in model.teacher.parameters())
            norms.append(norm([p.grad for p in text_parameters(model)]))
            if variant=='neighbor':query_norms.append(norm([model.student.score_query.weight.grad]))
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
        if variant!='no_text':assert norms[-1]>0,(variant,norms)
        if variant=='neighbor':assert query_norms[-1]>0,query_norms
        poison=episode.values.clone();poison[hidden]+=91.
        good=episode.build(fit,idx,hidden);bad=episode.build(fit,idx,hidden,values=poison)
        assert torch.equal(good['seed'],bad['seed']) and torch.equal(good['node_structure'],bad['node_structure'])
        with torch.no_grad():
            qa=exp.student_query(model,fit,idx,episode,hidden)
            qb=model.student(fit['features'][idx],bad,torch.arange(len(idx),device=device),use_text=True)
            assert torch.equal(qa,qb)
            ca,weights=retrieve(model,fit,keys,qa,idx,hidden)
            poisoned=fit['memory'].clone();poisoned[hidden]+=77.
            cb,_=retrieve(model,fit,keys,qa,idx,hidden,memory=poisoned)
            assert torch.equal(ca,cb) and float(weights[:,hidden].abs().max())==0
            changed=dict(fit['graph']);changed['text']=fit['graph']['text'].clone();changed['text'][:,1:]+=13.
            if variant!='reference':assert torch.equal(model.query(fit['features'],changed),model.query(fit['features'],fit['graph']))
            changed['text'][:,0]+=13.
            error=float((model.query(fit['features'],changed)-model.query(fit['features'],fit['graph'])).abs().max())
            if variant=='no_text':assert error==0
            if variant=='neighbor':
                assert error>0
                routing=routing_diagnostic(model,fit['graph'],idx)
                for level in routing.values():
                    assert level['mass_error']<1e-6 and level['zero_edge_violation']==0
                assert routing['root']['shuffled_text_weight_mae']>0
        checks['arms'][variant]=dict(text_gradient_first_four_steps=norms,query_projection_gradient_first_four_steps=query_norms,
            teacher_gradient_absent=True,old_graph_text_absent=variant!='reference',hidden_response_poison_error=0.,
            root_only_text_verified=variant!='reference',changed_root_text_query_max_error=error)
    checks['neighbor_initial_edge_weights_exact']=True
    return checks


def summary(rows,epoch):
    chosen=[r for r in rows if r['student_epoch']==epoch];base_rows={(r['teacher_seed'],r['student_seed']):r for r in chosen if r['variant']=='reference'}
    out={}
    for v in sorted({r['variant'] for r in chosen}):
        rr=[r for r in chosen if r['variant']==v];delta=[r['hold_PD']-base_rows[r['teacher_seed'],r['student_seed']]['hold_PD'] for r in rr]
        out[v]=dict(n=len(rr),mean_HOLD=float(np.mean([r['hold_PD'] for r in rr])),mean_TUNE=float(np.mean([r['tune_PD'] for r in rr])),
            mean_HOLD_change=float(np.mean(delta)),HOLD_wins=sum(d>0 for d in delta),worst_HOLD=min(r['hold_PD'] for r in rr))
    return dict(student_epoch=epoch,rows=chosen,summary=out)


def reference_rows():
    paths=['reports/metric_tuning_20260928/results.json','reports/metric_rate_confirm_20260928/results.json']
    return [r for path in paths for r in json.loads(Path(path).read_text())['rows'] if r['variant']=='matrix_lr003']


def run(out,teachers,variants):
    exp.RIDGE=.01;out.mkdir(parents=True,exist_ok=False)
    for name in ('teachers','checkpoints','predictions','logs','readouts'):(out/name).mkdir()
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    data=prior.load_inputs(out,device);attach_structure(data,out);fit,context=data[:2];episode=exp.EpisodeGraph(fit,context,out)
    assert fit['features'].shape[1]==176 and fit['graph']['text'].shape[-1]==64
    coordinates,target=fade.response_targets(fit,out)
    checks=preflight(fit,context,episode,device);write(out/'preflight.json',checks);emit('PREFLIGHT',checks)
    arms={f'{v}_t{t}_s{s}':dict(variant=v,teacher_seed=t,student_seed=s,anchor_dims=128) for v in variants for t in teachers for s in (123460,123461)}
    write(out/'protocol.json',dict(arms=arms,expected_saved_checkpoints=len(arms)*len(EPOCHS),save_epochs=EPOCHS,
        teacher_epochs=15,student_epochs=32,primary_endpoint=32,secondary_endpoint=16,variants=list(variants),teacher_seeds=list(teachers),
        teacher_anchor='Full128 weight1 through5; fade to.1 at15; teacher frozen during student training',
        genept='Same fixed FIT-PCA standardized GenePT64; zero for missing text; no pretrained predictor targets',
        paths=dict(reference='Existing additive graph-node GenePT projection',no_text='No text path',
            neighbor='Root GenePT64 and candidate PPI112 through bias-free 32D nonlinear scorer; relative weights on original graph'),
        replacement_contract='No old graph text_projection in neighbor/no_text; neighbor text enters only the root-conditioned edge scorer',
        graph=dict(neighbors=4,hops=2,topology='Original spectral PPI unchanged',node_structure='Existing PPI112 row-L2 normalized',
            score='v.T tanh(E e_j + T t_root)',normalization='Prior-weighted exponential tilt preserving original row mass and zero edges',
            initialization='Zero score_output; random score_node/query from isolated matched RNG'),
        student_lr='1e-3 epochs1-8;3e-4 epochs9-16;1e-4 epochs17-32',matrix_lr_ratio=.03,temperature_lr_ratio=.1,
        metric_regularization='.1*||W.T W-I||F^2/192 unchanged',new_path_lr='Student schedule and weight_decay1e-4; no new loss',
        counterfactual='At saved endpoints: zero or cyclically shift root text within each evaluation split; diagnostics only, never selection',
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
                log['routing_counterfactual']=counterfactual(model,data)
                assert cross.equal_state(cpu(model.teacher.state_dict()),states[config['teacher_seed']])
                save(out,model,opt,data,arm,config,epoch,rows,records,log)
                if config['variant']=='reference':
                    previous=next(r for r in reference_rows() if all(r[k]==config[k] for k in ('teacher_seed','student_seed')) and r['student_epoch']==epoch)
                    actual=rows[-1];err=max(abs(actual[k]-previous[k]) for k in ('hold_PD','tune_PD','temperature'));le=abs(actual['fit_reference_loss']-previous['fit_reference_loss'])
                    assert err<1e-7 and le<1e-6,(arm,epoch,err,le)
                    anchors.append(dict(config=actual['config'],score_error=err,reference_loss_error=le))
                if config['variant']=='no_text':
                    rr=json.loads(Path('reports/genept_replacement_20260928/results.json').read_text())['rows']
                    matches=[r for r in rr if r['variant']=='no_text' and all(r[k]==config[k] for k in ('teacher_seed','student_seed')) and r['student_epoch']==epoch]
                    if matches:
                        err=max(abs(rows[-1][k]-matches[0][k]) for k in ('hold_PD','tune_PD','temperature'))
                        assert err<1e-7,(arm,epoch,err)
                        anchors.append(dict(config=rows[-1]['config'],score_error=err,reference_loss_error=abs(rows[-1]['fit_reference_loss']-matches[0]['fit_reference_loss'])))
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
    data=core.load_saved(out,device);attach_structure(data,out,load=True);fit,context=data[:2];episode=exp.EpisodeGraph(fit,context,out,load=True)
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
        compare(rec['config']+'/counterfactual',counterfactual(model,data),log['routing_counterfactual'])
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
