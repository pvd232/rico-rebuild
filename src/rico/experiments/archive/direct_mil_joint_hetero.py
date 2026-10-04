"""Matched fresh-student test of joint heterogeneous response message passing."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_ag_relations as old
from rico.domain.joint_response_graph import JointEpisodes, JointResponseCore, RELATIONS

a,x,r,c,stage,recipe=old.a,old.x,old.r,old.c,old.stage,old.recipe
ARMS=('legacy','interaction','hetero','hetero_ag')
ASSETS=stage.ROOT/'direct_mil_ag_relations/36642732215-1'


def emit(name,value):recipe.emit('JOINT_HETERO_'+name,value)


def state_hash(items):
    h=hashlib.sha256()
    for name,value in sorted(items):
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def context(out):
    ctx,fit,prior_episode,assets,keys,shift,refs=old.load_context(out)
    legacy=dict(ctx,graph=dict(ctx['graph']))
    n=len(prior_episode.row);neighbors=torch.empty((n,4),dtype=torch.long,device='cuda')
    weights=torch.empty((n,4),device='cuda')
    graph_path=x.cloud_file(old.SCREEN,'interaction_graph.pt',refs,'cloud_results.ref.json')
    saved=torch.load(graph_path,map_location='cuda',weights_only=True)
    for split in x.SPLITS:
        roots=saved['nodes'][split][:,0]
        neighbors[roots]=saved['nodes'][split][:,1:5]
        weights[roots]=saved['graph'][split]['root_weight']
    episode=JointEpisodes(prior_episode.base,assets,dict(neighbors=neighbors,weights=weights))
    ctx=dict(ctx,graph={s:episode.descriptor(assets['roots'][s]) for s in x.SPLITS})
    return ctx,legacy,fit,episode,keys,shift,refs


def model_for(seed,arm,fit,episode,chunk):
    a.register();cfg=r.ARMS[old.parent.ARM].copy()
    assert cfg['epochs']==16 and cfg['family_noise']==.6 and not cfg.get('objective_readout')
    model=r.model_for(seed,cfg,fit)
    cpu=torch.random.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone()
    if arm!='legacy':model.core=JointResponseCore(model.core,episode,seed,arm,chunk)
    assert torch.equal(cpu,torch.random.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
    return model,cfg


def optimizer(model,cfg):
    opt=r.b.optimizer(model,True)
    opt.param_groups[-1]['multiplier']=cfg['ratio_rate']
    opt.param_groups[1]['multiplier']=cfg.get('matrix_rate',.3)
    opt.param_groups[2]['multiplier']=cfg.get('temperature_rate',.1)
    if isinstance(model.core,JointResponseCore) and model.core.eta.requires_grad:
        opt.add_param_group(dict(params=[model.core.eta],lr=.001,multiplier=1.,weight_decay=0.))
    expected={id(p) for p in model.parameters() if p.requires_grad}
    actual=[id(p) for group in opt.param_groups for p in group['params'] if p.requires_grad]
    assert len(actual)==len(set(actual)) and set(actual)==expected,'Optimizer coverage or duplicate'
    return opt


def groups(named):
    result=defaultdict(list)
    for i,(name,p) in enumerate(named):
        if name.startswith('core.layers.'):
            parts=name.split('.')
            key='/'.join(parts[1:5]) if parts[3]=='messages' else '/'.join(parts[1:4])
        elif name.startswith('core.student.'):key='student'
        elif name.startswith('core.text_projection.'):key='GenePT'
        elif name.startswith('core.graph_input.'):key='graph_to_student'
        elif name=='core.eta':key='AG_strength'
        else:key=name
        result[key].append(i)
    return result


def norm(vs):return math.sqrt(sum(float(v.detach().double().square().sum()) for v in vs if v is not None))


def grad_stats(vs,named,group):
    # One device-to-host transfer replaces hundreds of per-parameter scalar
    # synchronizations. FP64 reductions preserve the existing norm definition.
    zero=named[0][1].new_zeros((),dtype=torch.float64)
    squared=torch.stack([v.detach().double().square().sum() if v is not None else zero for v in vs])
    parameters=torch.stack([p.detach().double().square().sum() for _,p in named])
    gs,ps=torch.stack((squared,parameters)).cpu().tolist()
    total=math.sqrt(sum(gs));result={}
    for name,ix in group.items():
        gn=math.sqrt(sum(gs[i] for i in ix));pn=math.sqrt(sum(ps[i] for i in ix));count=sum(named[i][1].numel() for i in ix)
        result[name]=dict(norm=gn,rms=gn/math.sqrt(count),parameter_norm=pn,
                          relative_norm=gn/pn if pn>1e-12 else None,total_fraction=gn/total if total else 0.,parameters=count)
    return dict(total_norm=total,groups=result)


def cosine(left,right,ix):
    dot=sum(float((left[i].double()*right[i].double()).sum()) for i in ix if left[i] is not None and right[i] is not None)
    ln=norm([left[i] for i in ix]);rn=norm([right[i] for i in ix])
    return dot/(ln*rn) if ln*rn>1e-30 else None


def stats(t):
    t=t.detach().double()
    if not t.numel():
        return dict(rms=0.,norm=0.,abs_max=0.,finite=True,elements=0)
    return dict(rms=float(t.square().mean().sqrt()),norm=float(t.norm()),abs_max=float(t.abs().max()),finite=bool(torch.isfinite(t).all()))


def activations(core,folder=None):
    rows=[];channels={}
    for k,record in enumerate(getattr(core,'records',[])):
        row={}
        for name,v in record['fields'].items():
            item=stats(v)
            # A post-weighting contribution enters a sum directly; its gradient
            # is identical across relations by construction. It is not evidence
            # of branch-specific learning. Keep magnitudes, omit attribution.
            attributable=not name.endswith('_contribution')
            if v.grad is not None and attributable:
                item['gradient']=stats(v.grad)
                item['gradient_times_input_rms']=float((v.grad*v.detach()).square().mean().sqrt())
            if name.startswith('layer'):
                item['relations']={rel:stats(v[:,i]) for i,rel in enumerate(RELATIONS)}
                if v.grad is not None and attributable:
                    for i,rel in enumerate(RELATIONS):item['relations'][rel]['gradient']=stats(v.grad[:,i])
                if not attributable:item['gradient_attribution']='Omitted: identical adjoint after relation summation'
            row[name]=item
            if name in ('ag_raw','ag_log1p','ag_standardized'):
                channels[name+'_rms']=v.detach().square().mean(0).sqrt().cpu().numpy()
                if v.grad is not None:channels[name+'_gradient_rms']=v.grad.detach().square().mean(0).sqrt().cpu().numpy()
        row['attention']={}
        for layer,values in enumerate(record['attention']):
            layer_rows={}
            for rel,detail in values.items():
                entry=dict(entropy_edge_sum=float(-(detail['attention']*detail['attention'].clamp_min(1e-30).log()).sum()),
                    edge_count=len(detail['attention']))
                for name,value in detail.items():
                    entry[name]=stats(value)
                    if value.grad is not None:
                        entry[name]['gradient']=stats(value.grad)
                        entry[name]['gradient_times_input_rms']=float((value.grad*value.detach()).square().mean().sqrt())
                layer_rows[rel]=entry
            row['attention'][str(layer)]=layer_rows
        rows.append(row)
    if folder is not None and channels:np.savez_compressed(folder,**channels)
    return rows


def diagnostic(model,ctx,fit,episode,keys,idx,cfg,epoch,folder):
    model.eval();core=model.core
    if isinstance(core,JointResponseCore):core.capture_remaining=1;core.records=[]
    hidden=r.hide_for(episode,idx,torch.Generator(device='cuda').manual_seed(132331),cfg)
    total,parts,_,_=r.objective(model,ctx,fit,keys,idx,episode,hidden,cfg)
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];pars=[p for _,p in named];group=groups(named)
    per={}
    for name,term in parts.items():
        per[name]=list(torch.autograd.grad(term,pars,retain_graph=True,allow_unused=True))
    retrieval=[sum((per[k][i] for k in ('coefficient','gene_correlation') if per[k][i] is not None),torch.zeros_like(p)) for i,p in enumerate(pars)]
    for record in getattr(core,'records',[]):
        for v in record['fields'].values():
            if v.requires_grad:v.grad=None
        for layer in record['attention']:
            for detail in layer.values():
                for value in detail.values():
                    if value.requires_grad:value.grad=None
    model.zero_grad(set_to_none=True);total.backward()
    result=dict(epoch=epoch,losses={k:float(v.detach()) for k,v in parts.items()},
        per_loss={k:grad_stats(v,named,group) for k,v in per.items()},
        total=grad_stats([p.grad for p in pars],named,group),
        retrieval_gradient_cosines={g:{k:cosine(retrieval,per[k],ix) for k in ('alignment','reconstruction')} for g,ix in group.items()},
        activations=activations(core,folder/f'ag_channels_e{epoch}.npz'))
    if isinstance(core,JointResponseCore):
        result.update(eta=float(core.eta),blend=[float(layer.mix_logit.sigmoid()) for layer in core.layers])
        ei=next((i for i,(n,_) in enumerate(named) if n=='core.eta'),None)
        if ei is not None:result['signed_eta_by_loss']={k:float(v[ei]) if v[ei] is not None else None for k,v in per.items()}
        core.records=[];core.capture_remaining=0
    model.zero_grad(set_to_none=True)
    return result


def shared_hash(model):
    return state_hash([(n,p) for n,p in model.state_dict().items() if n.startswith(('core.student.','core.graph_input.','core.text_projection.')) or not n.startswith('core.')])


def preflight(args,ctx,legacy,fit,episode,keys,shift):
    seed=args.seeds[0];models={};configs={};initial={}
    idx=torch.tensor([0,851,1702],device='cuda')
    hidden=episode.hide(idx,torch.Generator(device='cuda').manual_seed(8871))
    for arm in ARMS:
        models[arm],configs[arm]=model_for(seed,arm,fit,episode,args.chunk)
        initial[arm]=dict(shared_sha256=shared_hash(models[arm]),state_sha256=state_hash(models[arm].state_dict().items()),
                          parameters=sum(p.numel() for p in models[arm].parameters() if p.requires_grad))
    assert len({v['shared_sha256'] for v in initial.values()})==1
    for name,value in models['hetero'].state_dict().items():assert torch.equal(value,models['hetero_ag'].state_dict()[name]),name
    for name,value in models['interaction'].state_dict().items():assert torch.equal(value,models['hetero'].state_dict()[name]),name
    for m in models.values():assert torch.count_nonzero(m.core.graph_input.weight)==0
    query={}
    for arm,m in models.items():
        m.eval();g=episode.base.build(idx,hidden) if arm=='legacy' else episode.build(idx,hidden)
        with torch.no_grad():query[arm]=m.query(ctx['student_features']['fit'][idx],g)
    for q in query.values():torch.testing.assert_close(q,query['legacy'],rtol=0,atol=0)
    # Node-level KNN parity and poisoning cover every hop, not just the root.
    poison_errors=[];knn_errors=[]
    for mask in (None,hidden):
        roots=episode.roots['fit'][idx[:1]]
        before=episode.prepare(roots,mask)
        altered=episode.values.clone();altered[idx[0]]+=1000
        if mask is not None:altered[mask]+=2000
        after=episode.prepare(roots,mask,altered)
        error=float((before['seed']-after['seed']).abs().max());assert error==0;poison_errors.append(error)
        pos=torch.arange(min(80,len(before['nodes'])),device='cuda');nodes=before['nodes'][pos]
        score=episode.similarity[nodes].clone();score[:,idx[0]]=-torch.inf
        if mask is not None:score[:,mask]=-torch.inf
        top=score.topk(16,dim=-1)
        proxy=((top.values/.18).softmax(-1)[...,None]*episode.values[top.indices]).sum(1)
        row=episode.row[nodes];observed=(row>=0)&(row!=idx[0])
        if mask is not None:observed &= ~mask[row.clamp_min(0)]
        expected=torch.where(observed[:,None],episode.values[row.clamp_min(0)],proxy)
        error=float((expected-before['seed'][pos]).abs().max());assert error<1e-6;knn_errors.append(error)
    # AG/no-AG parity is verified before the zero graph-to-student projection.
    pack=episode.prepare(episode.roots['fit'][idx],hidden)
    with torch.no_grad():
        gh=models['hetero'].core.one(pack);ga=models['hetero_ag'].core.one(pack)
        torch.testing.assert_close(gh,ga,rtol=0,atol=0)
    # Independent full-global-graph oracle for the compact two-hop compiler.
    core=models['hetero_ag'].core;root=episode.roots['fit'][idx[1]]
    full_score=episode.similarity.clone();full_score[:,idx[1]]=-torch.inf
    full_score[:,hidden]=-torch.inf;top=full_score.topk(16,dim=-1)
    proxy=((top.values/.18).softmax(-1)[...,None]*episode.values[top.indices]).sum(1)
    observed=(episode.row>=0)&(~hidden[episode.row.clamp_min(0)])
    seed_all=torch.where(observed[:,None],episode.values[episode.row.clamp_min(0)],proxy)
    h0=seed_all+core.text_projection(episode.text*(~observed)[:,None]);all_edges=[];root_edges=[]
    for relation in range(8):
        es=[];ed=[];ew=[];ea=[]
        for destination,rels in enumerate(episode.adjacency):
            ns,ws,ps=rels[relation];es.extend(ns);ed.extend([destination]*len(ns));ew.extend(ws);ea.extend(ps)
        all_edges.append(tuple(torch.as_tensor(v,device='cuda',dtype=torch.float32 if k==2 else torch.long) for k,v in enumerate((es,ed,ew,ea))))
        ns,ws,ps=episode.adjacency[int(root)][relation]
        root_edges.append((torch.as_tensor(ns,device='cuda'),torch.zeros(len(ns),device='cuda',dtype=torch.long),
                           torch.as_tensor(ws,device='cuda'),torch.as_tensor(ps,device='cuda')))
    support,_=core.ag(False)
    first,_=core.layers[0](h0,h0,all_edges,core.active,support,core.eta)
    dense,_=core.layers[1](first,first[root][None],root_edges,core.active,support,core.eta)
    compact=core.one(episode.prepare(root[None],hidden))
    torch.testing.assert_close(dense,compact,rtol=1e-5,atol=1e-6)
    parameter=core.layers[0].messages['depmap'].value.weight
    gd=torch.autograd.grad(dense.square().sum(),parameter)[0]
    gcpt=torch.autograd.grad(compact.square().sum(),parameter)[0]
    torch.testing.assert_close(gd,gcpt,rtol=2e-4,atol=1e-6)
    dense_error=float((dense-compact).abs().max())
    del first,dense,compact,h0,gd,gcpt,full_score,proxy
    # Exact chunk/checkpoint equivalence, with a nonzero diagnostic projection.
    probe=models['hetero_ag'];core=probe.core
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(9876)
        with torch.no_grad():core.graph_input.weight.normal_(0,.005)
    xi=ctx['student_features']['fit'][idx];graph=episode.build(idx,hidden)
    core.chunk=1;small=probe.query(xi,graph);small_g=torch.autograd.grad(small.square().sum()+small[:,0].sum(),core.layers[0].messages['depmap'].value.weight)[0]
    core.chunk=args.chunk;large=probe.query(xi,graph);large_g=torch.autograd.grad(large.square().sum()+large[:,0].sum(),core.layers[0].messages['depmap'].value.weight)[0]
    torch.testing.assert_close(small,large,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(small_g,large_g,rtol=2e-4,atol=1e-7)
    # A singleton GRN edge still responds to AG amplitude modulation.
    op=core.layers[0].messages['activation_up'];v=torch.arange(64,device='cuda').float()[None]/64
    e=(torch.zeros(1,dtype=torch.long,device='cuda'),torch.zeros(1,dtype=torch.long,device='cuda'),torch.ones(1,device='cuda'),torch.zeros(1,dtype=torch.long,device='cuda'))
    s=torch.tensor([.7],device='cuda');eta=torch.tensor(0.,device='cuda',requires_grad=True)
    output,_,_=op(v,v,e,s,eta);derivative=torch.autograd.grad(output.sum(),eta)[0];assert abs(float(derivative))>0
    del models,probe,core,small,large,small_g,large_g;gc.collect();torch.cuda.empty_cache()
    # Measure the real full-FIT reconstruction and verify delayed initial flow.
    model,cfg=model_for(seed,'hetero_ag',fit,episode,args.chunk);opt=optimizer(model,cfg)
    ix=torch.arange(128,device='cuda');hidden=episode.hide(ix,torch.Generator(device='cuda').manual_seed(seed+7441))
    flow=[];step_times=[];torch.cuda.reset_peak_memory_stats();start=time.time()
    for step in range(2):
        torch.cuda.synchronize();step_start=time.time()
        model.train();total,parts,_,_=r.objective(model,ctx,fit,keys,ix,episode,hidden,cfg)
        opt.zero_grad(set_to_none=True);total.backward()
        row=dict(step=step,graph_to_student=float(model.core.graph_input.weight.grad.norm()),
                 relation_gradients={rel:float(model.core.layers[0].messages[rel].value.weight.grad.norm()) for rel in RELATIONS},
                 GenePT=float(model.core.text_projection.weight.grad.norm()),AG=float(model.core.eta.grad))
        flow.append(row)
        if step==0:assert row['graph_to_student']>0 and max(row['relation_gradients'].values())==0
        else:assert min(row['relation_gradients'].values())>0 and row['GenePT']>0 and abs(row['AG'])>0
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();model.core.constrain()
        torch.cuda.synchronize();step_times.append(time.time()-step_start)
    torch.cuda.synchronize();elapsed=time.time()-start
    result=dict(passed=True,initial=initial,initial_query_bitwise_parity=True,AG_graph_bitwise_parity=True,
       constructor_RNG_unchanged=True,poison_errors=poison_errors,KNN_direct_mask_errors=knn_errors,
       chunk_query_and_gradient_parity=True,dense_global_graph_parity=True,dense_max_error=dense_error,
       AG_singleton_derivative=float(derivative),first_two_steps=flow,
       two_full_steps_seconds=elapsed,peak_GPU_GB=torch.cuda.max_memory_allocated()/1e9,
       full_step_seconds=step_times,estimated_seconds_per_arm=step_times[-1]*14*16,chunk=args.chunk,
       initialization='Common original zero graph-to-student and zero GenePT projection; nonzero identity relation/self maps, small named-seed attention/gates, blend0.38; graph gradients start after first optimizer update')
    c.write(args.out/'preflight.json',result);emit('PREFLIGHT',result)
    del model,opt;gc.collect();torch.cuda.empty_cache()
    return result


def baseline(seed,legacy,fit,episode,keys,shift,refs):
    model,_=model_for(seed,'legacy',fit,episode,32)
    root=old.root_for(seed);path=x.cloud_file(root,f'{old.parent.ARM}/s{seed}/model.pt',refs,'cloud_results.ref.json')
    model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state_dict'])
    prediction=a.current_predictions(model,legacy,keys,shift)
    receipt=c.panel.read_json(x.cloud_file(root,f'{old.parent.ARM}/s{seed}/result.json',refs,'cloud_results.ref.json'))
    for split in ('tune','hold'):
        score=float(c.panel.pearson_delta(prediction[split]['gene_delta'],c.load(r.SOURCE/'truth'/f'{split}.npz')['historical']))
        assert abs(score-receipt['current_policy'][split+'_PD'])<1e-10
    del model
    return prediction


def score_and_profile(folder,predictions,reference,fit,definitions):
    metrics={};profiles={};thresholds=np.quantile(np.sqrt(np.mean(fit['global_truth'].cpu().numpy().astype(np.float64)**2,axis=1)),[.25,.5,.75])
    for split in ('tune','hold'):
        truth=c.load(r.SOURCE/'truth'/f'{split}.npz');p=predictions[split]
        np.testing.assert_array_equal(p['perts'],truth['perts']);y=truth['historical'].astype(np.float64)
        def row_pd(z):
            v=z.astype(np.float64);v-=v.mean(1,keepdims=True);t=y-y.mean(1,keepdims=True)
            return (v*t).sum(1)/(np.linalg.norm(v,axis=1)*np.linalg.norm(t,axis=1)+1e-8)
        pd=row_pd(p['gene_delta']);ref=row_pd(reference[split]['gene_delta'])
        metrics[split+'_PD']=float(c.panel.pearson_delta(p['gene_delta'],y))
        mag=np.sqrt(np.mean(y*y,axis=1));bands=np.searchsorted(thresholds,mag)
        masks={f'FIT_response_Q{k+1}':bands==k for k in range(4)};families=defaultdict(list)
        for i,pert in enumerate(p['perts']):
            for family in definitions.get(str(pert).upper(),[]):families[family].append(i)
        for family,ix in families.items():
            mask=np.zeros(len(pd),bool);mask[ix]=True;masks['HGNC:'+family]=mask
        profiles[split]=[dict(group=name,n=int(mask.sum()),PD=float(pd[mask].mean()),delta_baseline=float((pd-ref)[mask].mean()),
            truth_RMS=float(mag[mask].mean()),prediction_RMS=float(np.sqrt(np.mean(p['gene_delta'][mask].astype(np.float64)**2,axis=1)).mean()),
            small_group=int(mask.sum())<10) for name,mask in masks.items() if mask.any()]
        c.save(folder/f'errors_{split}.npz',perts=p['perts'],pearson_delta=pd,baseline_PD=ref,truth_RMS=mag)
    c.write(folder/'error_profiles.json',dict(FIT_magnitude_thresholds=thresholds.tolist(),profiles=profiles))
    return metrics


def setup(args):
    args.out.mkdir(parents=True,exist_ok=True)
    if not (args.out/'assets').exists():shutil.copytree(ASSETS/'assets',args.out/'assets')
    receipt=c.panel.read_json(args.out/'assets/asset_receipt.json')
    assert c.base.sha(args.out/'assets/relations.pt')==receipt['relations_sha256']
    return context(args.out)


def run(args):
    ctx,legacy,fit,episode,keys,shift,refs=setup(args)
    check=preflight(args,ctx,legacy,fit,episode,keys,shift)
    if args.preflight_only:return
    assert check['estimated_seconds_per_arm']<1100,'Profile exceeds short-sprint budget; inspect before training'
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        seeds=args.seeds,arms=args.arms,epochs=16,teacher_retrained=False,no_ensemble=True,chunk=args.chunk,
        architecture='Two64D relation-aware layers replace the old response graph; no late residual branch',
        initial_state=check['initial'],split=dict(fit=1703,tune=82,hold=272),population='historical treated, current5-MAD controls',
        objective='Unchanged coefficient0.1 + genePearson0.2 + teacherAlignment1 + varpro0.1 + metricGram0.1; all-cell reliability',
        training_readout=dict(response_gain=1.,shift_ridge=10000.,temperature_multiplier=1.),inference_readout=a.POLICY,
        policy_mismatch='Intentionally common to all arms; graph is the sole intervention; no calibration sweep',
        optimizer='AdamW: student/graph1x, metric0.3x, temperature0.1x, biological balance30x; AG1x/no decay',
        schedule='0.001 epochs1-8,0.0003 epochs9-16; clip5; fixed last epoch, no early checkpoint selection',
        reconstruction='Full1703 FIT ordinary LOO; gradient checkpointing only, no subsampling or minibatch substitute',
        selection='TUNE primary; HOLD may decide ties within1e-5; HOLD is development; no ensemble',
        production_pointer_changed=False))
    definitions=r.family_definitions();rows=[]
    probe=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(132161))[:128]
    for seed in args.seeds:
        reference=baseline(seed,legacy,fit,episode,keys,shift,refs)
        streams={}
        for arm in args.arms:
            start=time.time();folder=args.out/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=False)
            model,cfg=model_for(seed,arm,fit,episode,args.chunk);opt=optimizer(model,cfg)
            ac=legacy if arm=='legacy' else ctx;ep=episode.base if arm=='legacy' else episode
            train_rng=torch.cuda.get_rng_state().clone()
            init=dict(shared_sha256=shared_hash(model),full_sha256=state_hash(model.state_dict().items()),
                parameters={n:stats(p) for n,p in model.named_parameters()},cuda_rng_sha256=state_hash([('rng',train_rng)]))
            c.write(folder/'initialization.json',init)
            named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];group=groups(named)
            diagnostics=[diagnostic(model,ac,fit,ep,keys,probe,cfg,0,folder)];c.write(folder/'diagnostics.json',diagnostics)
            assert torch.equal(train_rng,torch.cuda.get_rng_state()),'Diagnostics consumed training RNG'
            order_gen=torch.Generator(device='cuda').manual_seed(seed+29);hide_gen=torch.Generator(device='cuda').manual_seed(seed+7441)
            stream=hashlib.sha256();history=[];steps=[];failed=None;spikes=0
            torch.cuda.reset_peak_memory_stats()
            for epoch in range(1,17):
                epoch_start=time.perf_counter()
                lr=.001 if epoch<=8 else .0003
                for g in opt.param_groups:g['lr']=lr*g['multiplier']
                model.train();order=torch.randperm(len(keys),device='cuda',generator=order_gen);sums=defaultdict(float);norms=[]
                for step,start_row in enumerate(range(0,len(keys),128)):
                    ix=order[start_row:start_row+128];hidden=r.hide_for(ep,ix,hide_gen,cfg)
                    stream.update(ix.cpu().numpy().tobytes());stream.update(hidden.cpu().numpy().tobytes());stream.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
                    if arm!='legacy':model.core.capture_remaining=int(step==0);model.core.records=[]
                    total,parts,_,weights=r.objective(model,ac,fit,keys,ix,ep,hidden,cfg)
                    opt.zero_grad(set_to_none=True);total.backward()
                    gs=grad_stats([p.grad for _,p in named],named,group);gn=gs['total_norm'];norms.append(gn)
                    activation=activations(model.core,folder/f'ag_channels_training_e{epoch}.npz') if step==0 else []
                    row=dict(epoch=epoch,step=step,gradient=gs,clip_factor=min(1.,5./max(gn,1e-30)),activations=activation)
                    if arm!='legacy':row.update(eta=float(model.core.eta),eta_gradient=float(model.core.eta.grad) if model.core.eta.grad is not None else None)
                    spikes=spikes+1 if gn>50 or (arm!='legacy' and float(model.core.eta)>9) else 0
                    if not math.isfinite(gn) or spikes>=3:
                        failed=dict(reason='nonfinite_or_persistent_gradient_AG_guard',**row);c.write(folder/'stopped.json',failed);break
                    before=[p.detach().clone() for _,p in named] if step==0 else None
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
                    if arm!='legacy':model.core.constrain();model.core.records=[];model.core.capture_remaining=0
                    if before is not None:row['updates']=grad_stats([p.detach()-v for (_,p),v in zip(named,before)],named,group)
                    steps.append(row)
                    for name,value in parts.items():sums[name]+=len(ix)*float(value.detach())
                c.write(folder/'step_gradients.json',steps)
                if failed:break
                history.append(dict(epoch=epoch,lr=lr,losses={k:v/len(keys) for k,v in sums.items()},max_gradient_norm=max(norms),seconds=time.time()-start,
                    training_epoch_seconds=time.perf_counter()-epoch_start,peak_GPU_allocated_GB=torch.cuda.max_memory_allocated()/1e9))
                if epoch in (1,8,16):diagnostics.append(diagnostic(model,ac,fit,ep,keys,probe,cfg,epoch,folder));c.write(folder/'diagnostics.json',diagnostics)
                c.write(folder/'history.json',history);emit('EPOCH',dict(arm=arm,seed=seed,**history[-1]))
            if failed:
                rows.append(dict(arm=arm,seed=seed,failed=True));c.write(args.out/'results.json',rows)
                del model,opt;gc.collect();torch.cuda.empty_cache();continue
            streams[arm]=stream.hexdigest();assert len(set(streams.values()))==1,'Training stream drift between arms'
            model.eval();pred=a.current_predictions(model,ac,keys,shift)
            for split in x.SPLITS:c.save(folder/f'{split}.npz',**pred[split])
            metric=score_and_profile(folder,pred,reference,fit,definitions)
            torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),seed=seed,arm=arm,epoch=16,config=cfg),folder/'model.pt')
            row=dict(arm=arm,seed=seed,**metric,seconds=time.time()-start,checkpoint_sha256=c.base.sha(folder/'model.pt'),
                 prediction_sha256={s:c.base.sha(folder/f'{s}.npz') for s in x.SPLITS},peak_GPU_allocated_GB=torch.cuda.max_memory_allocated()/1e9,
                 training_stream_sha256=streams[arm],initial_shared_sha256=init['shared_sha256'],failed=False)
            if arm!='legacy':row['eta']=float(model.core.eta)
            if arm=='legacy':
                row['archived_prediction_max_error']={s:float(np.max(np.abs(pred[s]['gene_delta']-reference[s]['gene_delta']))) for s in ('tune','hold')}
                assert max(row['archived_prediction_max_error'].values())<1e-5,'Fresh legacy control did not reproduce saved recipe'
            c.write(folder/'result.json',row);rows.append(row);c.write(args.out/'results.json',rows);emit('RESULT',row)
            del model,opt,pred;gc.collect();torch.cuda.empty_cache()
        c.write(args.out/f'streams_s{seed}.json',streams)
    c.write(args.out/'input_references.json',refs)


def verify(args):
    ctx,legacy,fit,episode,keys,shift,refs=context(args.out);errors=[]
    rows=c.panel.read_json(args.out/'results.json')
    for row in rows:
        if row.get('failed'):continue
        folder=args.out/row['arm']/f"s{row['seed']}"
        assert c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
        model,_=model_for(row['seed'],row['arm'],fit,episode,args.chunk)
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=True)['state_dict'])
        pred=a.current_predictions(model,legacy if row['arm']=='legacy' else ctx,keys,shift)
        for split in x.SPLITS:
            assert c.base.sha(folder/f'{split}.npz')==row['prediction_sha256'][split]
            saved=c.load(folder/f'{split}.npz')
            for name,value in pred[split].items():np.testing.assert_array_equal(value,saved[name])
        errors.append(dict(arm=row['arm'],seed=row['seed'],max_error=0.))
        del model;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'runner_verification.json',dict(verified=True,host=socket.gethostname(),source_commit=os.environ['GITHUB_SHA'],
        rows=errors,failed_arms=[v for v in rows if v.get('failed')],no_ensemble=True))
    emit('VERIFIED',errors)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('run','verify'))
    p.add_argument('--out',type=Path,required=True);p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--seeds',nargs='+',type=int,default=[123460]);p.add_argument('--chunk',type=int,default=32)
    p.add_argument('--preflight-only',action='store_true');args=p.parse_args()
    assert socket.gethostname()=='mantra-rico-l4' and torch.cuda.is_available()
    stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False);c.base.seed_all(123460)
    globals()[args.phase](args)


if __name__=='__main__':main()
