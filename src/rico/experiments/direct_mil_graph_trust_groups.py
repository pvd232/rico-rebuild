"""Fresh graph trust-gate and PPI-group donor masking ablations.

All arms retain the full fading teacher anchor and the calibrated reconstruction
auxiliary. Grouping uses only the FIT-induced spectral-PPI topology. Cell
sampling/reliability diagnostics use observed FIT bags and same-run teachers.
"""
from __future__ import annotations
import argparse,copy,json,math,shutil
from collections import deque
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments import direct_mil_varpro_episodic as exp

engine,core,prior,cross,base,fade=exp.engine,exp.core,exp.prior,exp.cross,exp.base,exp.fade
write,emit,sha,cpu=exp.write,exp.emit,exp.sha,exp.cpu
TEACHERS=exp.TEACHERS;STUDENTS=exp.STUDENTS
VARIANTS=('reference','trust_gate','group_mask')
RIDGE=.01
CODE=['src/rico/experiments/direct_mil_graph_trust_groups.py',
      '.github/workflows/direct-mil-graph-trust-groups.yml',
      'reports/direct_mil_graph_trust_groups_protocol_2026-09-28.md',
      'reports/direct_mil_graph_trust_groups_review_2026-09-28.md']

class TrustGraphStudent(nn.Module):
    """Four-parameter correction to the shared logit; fixed graph edge weights."""
    def __init__(self,original):
        super().__init__()
        for name in ('student','msg','text_projection','alpha_logit'):setattr(self,name,getattr(original,name))
        self.trust_weight=nn.Parameter(self.alpha_logit.new_zeros(4))

    def gate(self,receiver,neighbors,weights,observed):
        message=(weights[...,None]*neighbors).sum(-2)
        mass=weights.sum(-1,keepdim=True).clamp_min(1e-8)
        coverage=(weights*observed.float()).sum(-1,keepdim=True)/mass
        energy=(weights*neighbors.square().mean(-1)).sum(-1,keepdim=True)
        disagreement=(weights*(neighbors-message[...,None,:]).square().mean(-1)).sum(-1,keepdim=True)/(energy+1e-6)
        mismatch=(1-F.cosine_similarity(receiver,message,dim=-1))[...,None]/2
        concentration=weights.square().sum(-1,keepdim=True)/mass.square()
        features=torch.cat((coverage,disagreement.clamp(0,1),mismatch.clamp(0,1),concentration.clamp(0,1)),-1)
        return torch.sigmoid(self.alpha_logit+(features*self.trust_weight).sum(-1,keepdim=True)),message

    def states(self,graph,idx,use_text):
        raw=graph['seed'][idx];text=graph['text'][idx] if use_text else torch.zeros_like(graph['text'][idx]);observed=graph['observed'][idx]
        seed=raw+self.text_projection(text)*(~observed)[...,None]
        root,child=seed[:,0],seed[:,1:5];grand=seed[:,5:].reshape(-1,4,4,64)
        ca,cm=self.gate(child,grand,graph['child_weight'][idx],observed[:,5:].reshape(-1,4,4))
        child_state=torch.where(observed[:,1:5,None],child,child+ca*self.msg(cm-child))
        ra,rm=self.gate(root,child_state,graph['root_weight'][idx],observed[:,1:5])
        return root+ra*self.msg(rm-root),ra,ca,observed

    def forward(self,x,graph,idx,*,use_text):
        state,*_=self.states(graph,idx,use_text)
        return self.student(torch.cat((x[idx],state),1))


def make_model(device,variant,teacher_seed,student_seed,anchor_dims=128):
    assert variant in VARIANTS
    model=exp.make_model(device,'combined',teacher_seed,student_seed,anchor_dims)
    if variant=='trust_gate':model.student=TrustGraphStudent(model.student)
    return model


class GroupEpisode(exp.EpisodeGraph):
    def __init__(self,episode,out):
        self.__dict__.update(episode.__dict__)
        roots=self.nodes[:,0].cpu().tolist();lookup={x:i for i,x in enumerate(roots)}
        self.adjacency=[set() for _ in roots]
        for i,row in enumerate(self.nodes[:,1:5].cpu().tolist()):
            for node in row:
                if node in lookup:
                    j=lookup[node]
                    if i!=j:self.adjacency[i].add(j);self.adjacency[j].add(i)
        rng=np.random.default_rng(prior.SEED+3711);order=rng.permutation(self.n);rank=np.empty(self.n,int);rank[order]=np.arange(self.n)
        seen=set();groups=[]
        for start in order:
            if int(start) in seen:continue
            group=[];queue=deque([int(start)]);queued={int(start)}
            while queue and len(group)<32:
                node=queue.popleft()
                if node in seen:continue
                seen.add(node);group.append(node)
                for other in sorted(self.adjacency[node],key=lambda z:rank[z]):
                    if other not in seen and other not in queued:queue.append(other);queued.add(other)
            groups.append(group)
        assert len(seen)==self.n and sum(map(len,groups))==self.n
        self.groups=[torch.tensor(g,device=self.nodes.device) for g in groups]
        self.group_id=torch.empty(self.n,dtype=torch.long,device=self.nodes.device)
        for i,g in enumerate(self.groups):self.group_id[g]=i
        self.group_sizes=torch.tensor([len(g) for g in self.groups],device=self.nodes.device)
        self.edges=torch.tensor([(i,j) for i,ns in enumerate(self.adjacency) for j in ns if i<j],device=self.nodes.device,dtype=torch.long)
        write(out/'ppi_groups.json',dict(groups=groups,max_group_size=32,sizes=[len(g) for g in groups],fit_only_edges=len(self.edges),source='Symmetrized FIT-induced top4 spectral-PPI graph; deterministic capped BFS; no response values or evaluation outcomes'))

    def hide(self,idx,generator):
        hidden=torch.zeros(self.n,dtype=torch.bool,device=idx.device);hidden[idx]=True
        remain=max(len(idx),math.ceil(exp.HIDE_FRACTION*self.n))-len(idx)
        order=torch.randperm(len(self.groups),generator=generator,device=idx.device).cpu().tolist()
        for i in order:
            available=self.groups[i][~hidden[self.groups[i]]]
            if len(available)>remain:
                available=available[torch.randperm(len(available),generator=generator,device=idx.device)[:remain]]
            hidden[available]=True;remain-=len(available)
            if remain==0:break
        assert remain==0 and hidden[idx].all()
        return hidden

    def mask_stats(self,hidden,idx):
        nearest=self.similarity[idx].clone();nearest.scatter_(1,idx[:,None],-torch.inf);nearest=nearest.topk(16,dim=1).indices
        edge_hidden=hidden[self.edges]
        return dict(hidden_fraction=float(hidden.float().mean()),knn16_surviving_fraction=float((~hidden[nearest]).float().mean()),
                    ppi_edge_both_hidden=float(edge_hidden.all(1).float().mean()),
                    fully_hidden_group_fraction=float((torch.zeros_like(self.group_sizes).scatter_add_(0,self.group_id,hidden.long())==self.group_sizes).float().mean()))


@torch.no_grad()
def gate_diagnostics(model,fit,episode,probe):
    if not isinstance(model.student,TrustGraphStudent):return {}
    idx=torch.arange(len(fit['memory']),device=fit['memory'].device)
    _,ra,ca,obs=model.student.states(fit['graph'],idx,True)
    hidden=episode.hide(probe,torch.Generator(device=idx.device).manual_seed(prior.SEED+7441))
    graph=episode.build(fit,probe,hidden);_,mr,mc,mo=model.student.states(graph,torch.arange(len(probe),device=idx.device),True)
    def stats(x):
        x=x.flatten();return dict(mean=float(x.mean()),std=float(x.std(unbiased=False)),min=float(x.min()),max=float(x.max()))
    return dict(weight=model.student.trust_weight.cpu().tolist(),shared_base=float(model.student.alpha_logit.sigmoid()),
        full_root=stats(ra),full_unobserved_children=stats(ca[~obs[:,1:5]]),masked_root=stats(mr),masked_unobserved_children=stats(mc[~mo[:,1:5]]))


@torch.no_grad()
def cell_diagnostics(fit,states,out,device):
    """Five disjoint random half-bag pairs; not an OOS model validation."""
    n=fit['mask'].sum(1);valid=n>=8;idx=torch.where(valid)[0]
    bag=fit['bag'][idx];mask=fit['mask'][idx];identity=fit['identity'][idx]
    views=[];coordinate=[];gen=torch.Generator(device=device).manual_seed(prior.SEED+8803)
    for repeat in range(5):
        scores=torch.rand(mask.shape,device=device,generator=gen).masked_fill(~mask,2.)
        order=scores.argsort(1);rank=order.argsort(1);a=mask&(rank<(mask.sum(1)//2)[:,None]);b=mask&~a
        views.append((a,b));means=[]
        for m in (a,b):means.append((bag*m[...,None]).sum(1)/m.sum(1)[:,None])
        aa,bb=means;ac=aa-aa.mean(0);bc=bb-bb.mean(0)
        av,bv=ac.square().mean(0),bc.square().mean(0);cov=(ac*bc).mean(0)
        rel=(2*cov/(av+bv+1e-8)).clamp(-1,1)
        coordinate.append(dict(split_half_reliability=rel.cpu().tolist(),between_variance=((av+bv)/2).cpu().tolist(),
            split_half_noise_variance=((ac-bc).square().mean(0)/2).cpu().tolist()))
    teacher_rows=[]
    for seed,state in states.items():
        model=make_model(device,'reference',seed,STUDENTS[0]);model.teacher.load_state_dict(state);model.eval()
        full,_=core.teacher_outputs(model,fit);target=fit['memory'];base_logits=full[idx]@full.T/.1;base_logits.scatter_(1,idx[:,None],-torch.inf)
        p=base_logits.softmax(1);base_corr=base.rowcorr_t(p@target,target[idx]);nearest=(full[idx]@full.T).scatter(1,idx[:,None],-torch.inf).max(1).values
        for repeat,(a,b) in enumerate(views):
            keys=[]
            for m in (a,b):
                chunks=[]
                for start in range(0,len(idx),128):chunks.append(model.teacher(identity[start:start+128],bag[start:start+128],m[start:start+128])[0])
                keys.append(torch.cat(chunks))
            ka,kb=keys;distance=1-F.cosine_similarity(ka,kb,dim=1);same_full=[];corr=[];kl=[]
            for k in keys:
                logits=(k@full.T/.1).scatter(1,idx[:,None],-torch.inf);prob=logits.softmax(1)
                corr.append(base.rowcorr_t(prob@target,target[idx]));same_full.append(1-(k*full[idx]).sum(1))
                kl.append((p*(p.clamp_min(1e-30).log()-prob.clamp_min(1e-30).log())).sum(1))
            teacher_rows.append(dict(teacher_seed=seed,repeat=repeat,split_cosine_mean=float(1-distance.mean()),
                split_cosine_distance_median=float(distance.median()),split_cosine_distance_p90=float(distance.quantile(.9)),
                full_to_half_distance_mean=float(torch.stack(same_full).mean()),
                distance_over_nearest_other_median=float((distance/(1-nearest).clamp_min(1e-6)).median()),
                full_loo_coefficient_corr=float(base_corr.mean()),half_loo_coefficient_corr=float(torch.stack(corr).mean()),
                corr_drop=float(base_corr.mean()-torch.stack(corr).mean()),donor_kl_full_to_half=float(torch.stack(kl).mean())))
    rel=np.mean([x['split_half_reliability'] for x in coordinate],axis=0)
    total_noise=np.mean([x['split_half_noise_variance'] for x in coordinate],axis=0)
    result=dict(scope='FIT cached selected bags only; half-bag sampling diagnostic, not full original-cell-pool resampling or OOS validation',
        perturbations_total=len(n),perturbations_with_at_least8_cells=len(idx),selected_cells=int(n.sum()),count_quantiles=torch.quantile(n.float(),n.new_tensor([0.,.1,.5,.9,1.],dtype=torch.float32)).cpu().tolist(),
        repeats=5,coordinate_by_repeat=coordinate,mean_coordinate_reliability=rel.tolist(),
        reliability_median=float(np.median(rel)),coordinates_below_half_reliability=int((rel<.5).sum()),
        noise_mass_in_low_reliability_coordinates=float(total_noise[rel<.5].sum()/max(total_noise.sum(),1e-12)),teacher=teacher_rows,
        teacher_resampling_signal=bool(np.mean([x['split_cosine_distance_median'] for x in teacher_rows])>.02 or np.mean([x['corr_drop'] for x in teacher_rows])>.01),
        reliability_scaling_signal=bool((rel<.5).sum()>=8 and total_noise[rel<.5].sum()/max(total_noise.sum(),1e-12)>.25),
        thresholds='Resampling: mean median split-key cosine distance>.02 or mean FIT LOO corr drop>.01. Scaling: >=8/64 axes reliability<.5 carrying >25% split noise.',
        old_predictor_supervision=False)
    write(out/'cell_diagnostics.json',result);return result


def preflight(fit,context,episode,group,out,device):
    checks=exp.preflight(fit,context,episode,device)
    a=make_model(device,'reference',TEACHERS[0],STUDENTS[0]);g=make_model(device,'trust_gate',TEACHERS[0],STUDENTS[0]);idx=torch.arange(128,device=device)
    a.eval();g.eval()
    for name,t in a.state_dict().items():assert torch.equal(t,g.state_dict()[name]),name
    with torch.no_grad():
        qa=a.query(fit['features'],fit['graph']);qg=g.query(fit['features'],fit['graph']);error=float((qa-qg).abs().max())
    assert error<1e-7,error
    # A deterministic perturbation to a disposable probe permits the graph
    # contribution to reach the output; the real initial graph-input block is zero.
    with torch.no_grad():
        block=g.student.student.body[0].weight[:,-64:]
        block.copy_(torch.randn(block.shape,device=device,generator=torch.Generator(device=device).manual_seed(9155))*.01)
    g.teacher.requires_grad_(False)
    with torch.no_grad():keys,_=core.teacher_outputs(g,fit)
    mask_stats={};poison_errors={}
    for name,masker in [('random',episode),('group',group)]:
        hidden=masker.hide(idx,torch.Generator(device=device).manual_seed(771))
        assert int(hidden.sum())==math.ceil(exp.HIDE_FRACTION*len(keys)) and hidden[idx].all()
        graph=masker.build(fit,idx,hidden);values=masker.values.clone();values[hidden]+=100.
        poison=masker.build(fit,idx,hidden,values=values)
        q=g.student(fit['features'][idx],graph,torch.arange(len(idx),device=device),use_text=True)
        pq=g.student(fit['features'][idx],poison,torch.arange(len(idx),device=device),use_text=True)
        assert torch.equal(q,pq);poison_errors[name]=float((q-pq).abs().max())
        mask_stats[name]=group.mask_stats(hidden,idx)
        loss,_=exp.terms(g,fit,keys,idx,'combined',1,masker,hidden);g.zero_grad(set_to_none=True);loss.backward()
        assert g.student.trust_weight.grad is not None and float(g.student.trust_weight.grad.norm())>0
        assert all(p.grad is None for p in g.teacher.parameters())
    # Average many matched budgets to check that group masking actually clusters.
    sampled={name:[] for name in ('random','group')}
    for seed in range(20):
        queries=torch.randperm(group.n,generator=torch.Generator(device=device).manual_seed(431+seed),device=device)[:128]
        for name,masker in [('random',episode),('group',group)]:
            hidden=masker.hide(queries,torch.Generator(device=device).manual_seed(131+seed));sampled[name].append(group.mask_stats(hidden,queries))
    averages={name:{k:float(np.mean([r[k] for r in rr])) for k in rr[0]} for name,rr in sampled.items()}
    assert averages['group']['ppi_edge_both_hidden']>averages['random']['ppi_edge_both_hidden']
    checks.update(gate_neutral_initial_prediction_error=error,gate_hidden_response_poison_errors=poison_errors,
        gate_nonzero_gradient_verified=True,group_definition=json.loads((out/'ppi_groups.json').read_text()),mask_examples=mask_stats,mask_20_repeat_average=averages,
        gate_features=['visible_observed_neighbor_weight_fraction','normalized_neighbor_disagreement','receiver_message_cosine_mismatch','edge_weight_concentration'])
    return checks


def full_losses(model,fit,keys,variant,epoch):return exp.full_losses(model,fit,keys,'combined',epoch)


def run(out):
    exp.RIDGE=RIDGE;out.mkdir(parents=True,exist_ok=False)
    for n in ('teachers','checkpoints','predictions','logs','readouts'):(out/n).mkdir()
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda')
    data=prior.load_inputs(out,device);fit,context=data[:2];episode=exp.EpisodeGraph(fit,context,out);group=GroupEpisode(episode,out)
    coordinates,target=fade.response_targets(fit,out);checks=preflight(fit,context,episode,group,out,device);write(out/'preflight.json',checks);emit('PREFLIGHT',checks)
    arms={f'{v}_t{t}_s{s}':dict(variant=v,teacher_seed=t,student_seed=s,anchor_dims=128) for v in VARIANTS for t in TEACHERS for s in STUDENTS}
    write(out/'protocol.json',dict(arms=arms,teacher_epochs=15,student_epochs=32,primary_endpoint=32,secondary_endpoint=16,
        teacher_anchor='Full128, 1 through5, linear to.1 at15; frozen during student training',student_alignment_weight=1.,
        reconstruction=dict(ridge=RIDGE,weight=.1,scope='Exact affine full-FIT readout; ordinary complete FIT graph; no inference decoder'),
        variants=dict(reference='Current combined recipe; random20% donor masking',trust_gate='Reference plus four-parameter node trust gate, neutral initialization',group_mask='Reference with capped-BFS PPI group masking, same exact donor budget'),
        gate_features=checks['gate_features'],training_splits=['fit'],old_predictor_supervision=False,ensembles=False,joint_updates=0,
        diagnostics='FIT-only five half-bag splits, response64 split-half reliability, same-run teacher sensitivity',
        confirmation_gate='Mean HOLD gain>=.0002 with>=3/4 paired wins and worst HOLD decline<=.0001; no automatic combination of gates and groups',
        HOLD_used_for_development=True,HOLD_used_for_checkpoint_selection=False))
    states={}
    for t in TEACHERS:
        model=make_model(device,'reference',t,STUDENTS[0]);states[t]=engine.train_teacher(model,fit,target,coordinates,out/'teachers'/'d128'/str(t),t,128);del model
    diag=cell_diagnostics(fit,states,out,device);checks['cell_diagnostics']=diag;write(out/'preflight.json',checks)
    emit('CELL_DIAGNOSTICS',{k:v for k,v in diag.items() if k not in ('coordinate_by_repeat','mean_coordinate_reliability','teacher')})
    probe=torch.randperm(len(fit['memory']),generator=torch.Generator().manual_seed(prior.SEED+8701))[:128].to(device)
    write(out/'gradient_probe.json',dict(indices=probe.cpu().tolist(),scope='Shared student/GNN fixed FIT128, actual arm mask; auxiliary readout solved on all FIT',teacher_frozen=True))
    rows,records,history=[],[],[]
    for arm,config in arms.items():
        v,t,s=(config[k] for k in ('variant','teacher_seed','student_seed'));masker=group if v=='group_mask' else episode
        model=make_model(device,**config);torch.save(cpu(model.state_dict()),out/('initial_'+arm+'.pt'));model.teacher.load_state_dict(states[t]);model.teacher.requires_grad_(False);model.eval()
        with torch.no_grad():keys,_=core.teacher_outputs(model,fit)
        scorer=[p for n,p in model.named_parameters() if not n.startswith(('teacher.','student.','auxiliary.'))]
        opt=torch.optim.AdamW([dict(params=list(model.student.parameters())+list(model.auxiliary.parameters()),weight_decay=.0001),dict(params=scorer,weight_decay=0.)],lr=.001,fused=True)
        order_gen=torch.Generator(device=device).manual_seed(prior.SEED+29);episode_gen=torch.Generator(device=device).manual_seed(prior.SEED+6731);logs=[]
        for epoch in range(33):
            sums={};mask_sums={};norm_sum=0.;clip_count=0;steps=0;lr=.001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
            opt.param_groups[0]['lr']=lr;opt.param_groups[1]['lr']=.1*lr
            if epoch:
                model.train();model.teacher.eval();order=torch.randperm(len(keys),generator=order_gen,device=device)
                for start in range(0,len(order),128):
                    idx=order[start:start+128];hidden=masker.hide(idx,episode_gen)
                    loss,parts=exp.terms(model,fit,keys,idx,'combined',epoch,masker,hidden)
                    opt.zero_grad(set_to_none=True);loss.backward();assert all(p.grad is None for p in model.teacher.parameters())
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);norm_sum+=float(norm);clip_count+=int(float(norm)>5);steps+=1;opt.step()
                    for k,z in parts.items():sums[k]=sums.get(k,0.)+len(idx)*float(z.detach())
                    for k,z in group.mask_stats(hidden,idx).items():mask_sums[k]=mask_sums.get(k,0.)+len(idx)*z
            row=dict(epoch=epoch,lr=lr,alignment_weight=1.,reconstruction_weight=.1,minibatch={k:z/len(keys) for k,z in sums.items()},
                full_fit=full_losses(model,fit,keys,v,epoch),gradient_probe=exp.gradient_probe(model,fit,keys,probe,'combined',masker,epoch),
                mask_stats={k:z/len(keys) for k,z in mask_sums.items()},gate=gate_diagnostics(model,fit,masker,probe),
                mean_preclip_global_gradient_norm=norm_sum/max(1,steps),clipped_minibatch_fraction=clip_count/max(1,steps))
            logs.append(row)
            if epoch in exp.SAVE_EPOCHS:
                assert cross.equal_state(cpu(model.teacher.state_dict()),states[t]);exp.save(out,model,opt,data,arm,config,epoch,rows,records,logs);emit('LOSSES',dict(arm=arm,**row))
            history.append(dict(arm=arm,**row));write(out/'logs'/(arm+'.json'),dict(arm=arm,config=config,epochs=logs))
            if epoch in exp.SAVE_EPOCHS:write(out/'progress.json',dict(rows=rows,history=history))
        del model,opt
    reference=json.loads(Path('reports/donor_ridge_combined_20260928/results.json').read_text());anchors=[]
    for row in rows:
        if row['variant']!='reference':continue
        old=next(z for z in reference['rows'] if all(z[k]==row[k] for k in ('teacher_seed','student_seed','student_epoch')))
        score=max(abs(row[k]-old[k]) for k in ('hold_PD','tune_PD','temperature'));loss=abs(row['fit_reference_loss']-old['fit_reference_loss'])
        assert score<1e-7 and loss<1e-6,(row['config'],score,loss);anchors.append(dict(config=row['config'],score_error=score,reference_loss_error=loss))
    write(out/'anchor_verification.json',dict(verified=True,max_score_error=max(x['score_error'] for x in anchors),max_reference_loss_error=max(x['reference_loss_error'] for x in anchors),rows=anchors))
    write(out/'results.json',dict(rows=rows,history=history,primary=engine.summary(rows,32),secondary=engine.summary(rows,16),no_old_predictor_supervision=True,HOLD_used_for_checkpoint_selection=False))
    for name in CODE:
        path=out/'code'/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,path)
    write(out/'model_manifest.json',dict(checkpoints=records,files_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}));emit('COMPLETE',engine.summary(rows,32)['summary'])


def verify(out):
    exp.RIDGE=RIDGE
    verify_impl(out)


def verify_impl(out):
    torch.backends.mha.set_fastpath_enabled(False);device=torch.device('cuda');manifest=json.loads((out/'model_manifest.json').read_text());results=json.loads((out/'results.json').read_text())
    for name,digest in manifest['files_sha256'].items():assert sha(out/name)==digest,name
    data=core.load_saved(out,device);fit=data[0];errors={}
    for path in sorted(out.glob('initial_*.pt')):
        arm=path.stem.removeprefix('initial_');row=next(r for r in results['rows'] if r['arm']==arm);config={k:row[k] for k in ('variant','teacher_seed','student_seed','anchor_dims')}
        model=make_model(device,**config);assert cross.equal_state(cpu(model.state_dict()),torch.load(path,map_location='cpu',weights_only=True))
    for rec in manifest['checkpoints']:
        payload=torch.load(out/rec['path'],map_location=device,weights_only=True);config=payload['config'];model=make_model(device,**config);model.load_state_dict(payload['state_dict'])
        metrics,pred,keys=cross.evaluate(model,*data);metrics['fit_reference_loss']=metrics.pop('fit_loss');row=next(r for r in results['rows'] if r['config']==rec['config'])
        expected=np.load(out/'teachers'/'d128'/str(config['teacher_seed'])/'keys.npy');errors[rec['config']+'/keys']=float(np.abs(keys-expected).max())
        for k,v in metrics.items():errors[rec['config']+'/'+k]=abs(v-row[k])
        log=json.loads((out/'logs'/(row['arm']+'.json')).read_text())['epochs'][row['student_epoch']]
        for k,v in full_losses(model,fit,torch.tensor(keys,device=device),config['variant'],row['student_epoch']).items():errors[rec['config']+'/loss/'+k]=abs(v-log['full_fit'][k])
        diagnostic,(w,b)=exp.decoder_diagnostic(model,fit);saved=torch.load(out/'readouts'/(rec['config']+'.pt'),map_location=device,weights_only=True)
        errors[rec['config']+'/decoder/weight']=float((w-saved['weight']).abs().max());errors[rec['config']+'/decoder/bias']=float((b-saved['bias']).abs().max())
        for k,v in diagnostic.items():
            if isinstance(v,(int,float)):errors[rec['config']+'/decoder/'+k]=abs(v-row['decoder_diagnostic'][k])
        for split in ('tune','hold'):
            with np.load(out/'predictions'/(row['config']+'_'+split+'.npz'),allow_pickle=False) as z:
                for k,v in pred[split].items():errors[rec['config']+'/'+split+'/'+k]=float(np.abs(v-z[k]).max())
    assert max(errors.values())<1e-6,max(errors.values())
    write(out/'runner_verification.json',dict(verified=True,fresh_process=True,fresh_initialization_verified=True,no_old_predictor_supervision=True,teacher_frozen_verified=True,loss_logs_verified=True,analytic_decoder_verified=True,model_count=len(manifest['checkpoints']),max_error=max(errors.values()),errors=errors));emit('VERIFIED',dict(models=len(manifest['checkpoints']),max_error=max(errors.values())))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('run','verify'));p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.command=='run':run(a.out)
    else:verify(a.out)
if __name__=='__main__':main()
