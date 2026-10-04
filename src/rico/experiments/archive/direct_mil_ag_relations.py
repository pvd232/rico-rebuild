"""Eight-epoch matched continuation: curated GRN, cached AG context, and DepMap."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import time

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_interaction_graph_probe as parent
from rico.domain.archive.typed_response_graph import RELATIONS, RelationEpisodes, TypedResponseCore, tensor_stats

a, x, r, c, stage, recipe = parent.a, parent.x, parent.r, parent.c, parent.stage, parent.recipe
SCREEN = stage.ROOT/'direct_mil_interaction_graph/36632180265-1'
CONFIRM = stage.ROOT/'direct_mil_interaction_graph/36632288390-1'
CURATED = stage.ROOT/'direct_mil_identity/sources_v1'
AG_PATH = stage.ROOT/'direct_mil_gap/modern_descriptor_sources/alphagenome_raw.npz'
AG_SHA = 'e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3'
HGNC_SHA = '54b5b60ab82d1640a66e98fb4eec2f30ba5807c2d5c684150f17f72554cd39aa'
HGNC_PATH = stage.ROOT/'graph_context_prior_recovery/36095850817/payloads'/HGNC_SHA/'hgnc_complete_set.json'
DEP_REV = '2915d95e38db8f8606f0349b3fe5378b51b0a319cca9ecaddba841202c03d727'
DEP_SHA = '233492bdb9ea5652456c46c442c6189946e726d590be9e3ef44c428e9a79f348'
ARMS = dict(control=(False,False,False,False), depmap=(False,True,False,False),
            grn=(True,False,False,False), grn_depmap=(True,True,False,False),
            grn_ag=(True,False,True,False), grn_ag_depmap=(True,True,True,False),
            grn_ag_wrong_tf=(True,False,True,True), grn_ag_depmap_wrong_tf=(True,True,True,True),
            grn_depmap_frozen=(True,True,False,False), grn_ag_depmap_frozen=(True,True,True,False))


def emit(name, value):
    recipe.emit('RELATION_'+name,value)


def authenticated(path, expected, refs):
    assert c.base.sha(path)==expected, str(path)
    refs[str(path)]=expected
    return path


def root_for(seed):
    return SCREEN if seed==123460 else CONFIRM


def feature_stats(v):
    v=np.asarray(v,dtype=np.float64)
    assert np.isfinite(v).all()
    return dict(shape=list(v.shape),rms=float(np.sqrt(np.mean(v*v))),
                minimum=float(v.min()),maximum=float(v.max()),
                abs_quantiles=np.quantile(np.abs(v),[.5,.9,.99,.999,1]).tolist())


def build_assets(args):
    from rico.experiments.archive.direct_mil_identity_assets import fetch_snapshot_files
    out=args.out/'assets';out.mkdir(parents=True,exist_ok=True);refs={}
    graph_path=x.cloud_file(SCREEN,'interaction_graph.pt',refs,'cloud_results.ref.json')
    graph=torch.load(graph_path,map_location='cpu',weights_only=True)
    input_path=x.cloud_file(r.SOURCE.parent,'expanded/inputs.npz',refs,'cloud_results.ref.json')
    data=c.load(input_path);n=len(graph['family'])
    names=np.empty(n,dtype=object);text=np.empty((n,64),np.float32)
    roots={s:graph['nodes'][s][:,0].numpy() for s in x.SPLITS}
    for s in x.SPLITS:
        names[roots[s]]=data['perts_'+s]
        text[roots[s]]=graph['graph'][s]['text'][:,0].numpy()
    assert len(set(names))==n==2057
    authenticated(CURATED/'features.npz','ea61fcbde4716ca8629ac97566a86f9a2c41b12d4d65f4b00c0da6ba8c4a428b',refs)
    with np.load(CURATED/'features.npz',allow_pickle=True) as f:
        pinned_names=dict(zip(f['names'].astype(str),f['hgnc_ids'].astype(str)))
    authenticated(HGNC_PATH,HGNC_SHA,refs)
    docs=c.panel.read_json(HGNC_PATH)['response']['docs'];exact={d['symbol']:d['hgnc_id'] for d in docs}
    aliases=defaultdict(set)
    for d in docs:
        for v in d.get('alias_symbol',[])+d.get('prev_symbol',[]):aliases[v].add(d['hgnc_id'])
    def resolve(v):
        if v in exact:return exact[v]
        if v in pinned_names:return pinned_names[v]
        return next(iter(aliases[v])) if len(aliases[v])==1 else None
    ids=[resolve(str(v)) for v in names];assert None not in ids and len(set(ids))==n
    axis={h:i for i,h in enumerate(ids)}
    authenticated(CURATED/'features.npz','ea61fcbde4716ca8629ac97566a86f9a2c41b12d4d65f4b00c0da6ba8c4a428b',refs)
    authenticated(CURATED/'relations.npz','64bbd79e81d726757739eb07d214ff1eb13c158a9db487f9dc8675fb19a31ca0',refs)
    with np.load(CURATED/'features.npz',allow_pickle=True) as f:
        old_ids=f['hgnc_ids'].astype(str)
    old_to_new=np.array([axis[v] for v in old_ids]);assert len(set(old_to_new))==n
    relation_edges=[]
    with np.load(CURATED/'relations.npz') as f:
        for k in ('grn_activation','grn_repression','grn_unsigned'):
            e=old_to_new[f[k]]
            relation_edges.extend([e,e[::-1]])  # neighbor -> root: upstream, downstream
    dep_receipts=fetch_snapshot_files(out/'depmap',DEP_REV,['depmap_relation.npz','depmap_metadata.json'])
    authenticated(out/'depmap/depmap_relation.npz',DEP_SHA,refs)
    with np.load(out/'depmap/depmap_relation.npz') as f:
        dep_map=np.array([axis[v] for v in f['hgnc_ids'].astype(str)])
        dep=dep_map[f['relation_depmap']]
    assert dep.shape==(2,63178)
    assert set(map(tuple,dep.T))==set(map(tuple,dep[::-1].T))
    relation_edges.append(dep)

    authenticated(AG_PATH,AG_SHA,refs)
    with np.load(AG_PATH,allow_pickle=True) as z:
        ag_names=z['genes'].astype(str);lookup={resolve(v):i for i,v in enumerate(ag_names)}
        assert len(lookup)==n and None not in lookup
        reindex=np.array([lookup[h] for h in ids]);assert z['coverage_mask'][reindex].all()
        groups=z['feature_groups'].astype(str)
        cols=np.flatnonzero(groups=='alphagenome.CHIP_TF').reshape(306,128)
        labels=z['track_names'].astype(str)[cols[:,0]]
        fn=z['feature_names'].astype(str)[cols]
        for ch in range(306):
            for j in range(128):
                assert fn[ch,j].endswith(f'.bin_{j:04d}.relbp_{-8192+128*j:+d}')
        values=z['values']
        promoter=values[:,cols[:,56:72].reshape(-1)].reshape(n,306,16).mean(2,dtype=np.float64)
        del values
        promoter=promoter[reindex].astype(np.float32)
        intervals=z['intervals'][reindex].astype(str)
    assert np.isfinite(promoter).all() and promoter.min()>=0
    target_labels=[re.split(r'_(?:genetically_modified|stably_expressing)',v.split('_TF_ChIP-seq_',1)[1],maxsplit=1)[0] for v in labels]
    channel_ids=[resolve(v) for v in target_labels]
    # Phosphorylated POLR2A assay states are not treated as additional regulators.
    unresolved=sorted({v for v,h in zip(target_labels,channel_ids) if h is None})
    assert unresolved==['POLR2AphosphoS2','POLR2AphosphoS5'],unresolved
    u=np.log1p(promoter.astype(np.float64));mu=u[roots['fit']].mean(0);sd=u[roots['fit']].std(0)
    floor=max(1e-6,.01*float(np.median(sd[sd>1e-8])))
    denom=np.maximum(sd,floor);valid=sd>1e-8
    protein_ids=sorted({h for h,v in zip(channel_ids,valid) if h is not None and v})
    paxis={h:i for i,h in enumerate(protein_ids)}
    mapping=np.zeros((306,len(protein_ids)),np.float32)
    for h,j in paxis.items():
        channels=[i for i,v in enumerate(channel_ids) if v==h and valid[i]]
        mapping[channels,j]=1./len(channels)
    normalized=(u-mu)/denom
    protein=normalized@mapping
    neighborhoods=[set() for _ in range(n)]
    for e in relation_edges:
        assert (e[0]!=e[1]).all() and len(set(map(tuple,e.T)))==e.shape[1]
        for neighbor,root in e.T:neighborhoods[root].add(int(neighbor))
    width=max(map(len,neighborhoods));neighbors=np.tile(np.arange(n)[:,None],(1,width))
    positions=[]
    for i,ns in enumerate(neighborhoods):
        vs=sorted(ns);neighbors[i,:len(vs)]=vs;positions.append({j:k for k,j in enumerate(vs)})
    weights=np.zeros((n,7,width),np.float32);pair=np.full((n,7,width),-1,np.int32)
    coverage=[]
    for ri,e in enumerate(relation_edges):
        degree=np.bincount(e[1],minlength=n);covered=0
        for neighbor,root in e.T:
            k=positions[root][int(neighbor)];weights[root,ri,k]=1./degree[root]
            if ri<6:
                tf,gene=(neighbor,root) if ri%2==0 else (root,neighbor)
                h=ids[tf]
                if h in paxis:pair[root,ri,k]=gene*len(protein_ids)+paxis[h];covered+=1
        coverage.append(dict(relation=RELATIONS[ri],edges=e.shape[1],nodes=int((degree>0).sum()),
                             singleton_nodes=int((degree==1).sum()),AG_edges=covered))
    assert [v['AG_edges'] for v in coverage[:6:2]]==[256,40,280],coverage
    for ri in (0,2,4):
        for tf,gene in relation_edges[ri].T:
            assert pair[gene,ri,positions[gene][int(tf)]]==pair[tf,ri+1,positions[tf][int(gene)]]
    # Wrong-TF comparator changes only identities of available regulators.
    covered_tf=sorted({int(v%len(protein_ids)) for v in pair.flatten() if v>=0})
    permutation=np.arange(len(protein_ids));rotated=np.roll(covered_tf,1);permutation[covered_tf]=rotated
    assert all(permutation[j]!=j for j in covered_tf)
    bundle=dict(neighbors=torch.as_tensor(neighbors),weights=torch.as_tensor(weights),ag_pair=torch.as_tensor(pair.astype(np.int64)),
                text=torch.as_tensor(text),roots={s:torch.as_tensor(v) for s,v in roots.items()},
                ag_promoter=torch.as_tensor(promoter),ag_mean=torch.as_tensor(mu.astype(np.float32)),
                ag_std=torch.as_tensor(denom.astype(np.float32)),ag_mapping=torch.as_tensor(mapping),
                ag_shuffle=torch.as_tensor(permutation))
    torch.save(bundle,out/'relations.pt')
    c.save(out/'ag_normalization.npz',mean=mu,std=denom,original_std=sd,valid=valid,channel_to_protein=mapping,
           fit_rows=roots['fit'],names=np.asarray(names,str),hgnc_ids=np.asarray(ids),intervals=intervals)
    channel_rows=[]
    for i,label in enumerate(labels):
        category='CRISPR_insertion' if 'genetically_modified' in label else ('BAC_tagging' if 'stably_expressing' in label else 'no_modification_label')
        channel_rows.append(dict(channel=i,label=str(label),protein_label=target_labels[i],hgnc_id=channel_ids[i],
            assay_context=category,used=bool(valid[i] and channel_ids[i] in paxis),FIT_std=float(sd[i]),
            denominator=float(denom[i]),floored=bool(sd[i]<floor),raw=feature_stats(promoter[:,i]),
            standardized=feature_stats(normalized[:,i])))
    c.write(out/'channels.json',channel_rows)
    c.write(out/'asset_receipt.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        cache_sha256=AG_SHA,relations_sha256=c.base.sha(out/'relations.pt'),input_hashes=refs,depmap_sources=dep_receipts,
        names=names.tolist(),hgnc_ids=ids,protein_ids=protein_ids,relations=coverage,max_neighbor_union=width,
        AG_coverage_edges=576,AG_regulators=28,normalization_FIT_only=True,sd_floor=floor,
        floor_policy='max(1e-6, 1% median nonconstant FIT log1p channel SD); no value clipping',
        raw_promoter=feature_stats(promoter),log1p=feature_stats(u),standardized=feature_stats(normalized),
        protein=feature_stats(protein),assay_weighting='Equal normalized channels per canonical protein; no modification penalty',
        AG_window='Cached TSS +/-1024bp, bins56:72; reference predicted binding, not causal or signed effects',
        AG_original_API_revision='not recorded; exact existing cache bytes pinned',
        graph_semantics='6 directed traversal/sign types plus binary symmetric DepMap; no self edges or new truncation',
        wrong_tf_permutation=permutation.tolist(),unresolved_channel_labels=unresolved,
        TUNE_HOLD_response_labels_used=False))
    emit('ASSETS',dict(relations=coverage,AG_standardized_max=float(np.abs(normalized).max()),std_floor=floor))


def load_context(out):
    refs={}
    for relative in ('inputs.npz','teacher_inputs.npz','graph.pt',
                     'active/identities/split_go_learned/metadata.json',
                     'truth/fit.npz','truth/tune.npz','truth/hold.npz'):
        x.cloud_file(r.SOURCE.parent,'expanded/'+relative,refs,'cloud_results.ref.json')
    ctx,fit,_,_=x.load(r.SOURCE)
    graph=torch.load(x.cloud_file(SCREEN,'interaction_graph.pt',refs,'cloud_results.ref.json'),map_location='cuda',weights_only=True)
    ctx['graph']=graph['graph']
    assets=torch.load(out/'assets/relations.pt',map_location='cuda',weights_only=True)
    assert c.base.sha(out/'assets/relations.pt')==c.panel.read_json(out/'assets/asset_receipt.json')['relations_sha256']
    base=x.SplitEpisodeGraph(ctx,graph['family'],graph['nodes'],graph['values'])
    episodes=RelationEpisodes(base,assets)
    for s in x.SPLITS:ctx['graph'][s]=episodes.attach(ctx['graph'][s],assets['roots'][s])
    key_path=x.cloud_file(parent.PARENT,'teacher_cell_farthest192/keys.npz',refs,'cloud_results.ref.json')
    keys=x.tensor(c.load(key_path)['keys'])
    # The snapshot also contains a capped-stats reference with the same basename.
    # Authenticate the full-cell artifact explicitly, avoiding suffix ambiguity.
    rel_path=authenticated(parent.PARENT/'FIT_reliability.npz',
        '0a39498f11739fc00a8953c3a16b7162bdb57db36040b84749bb97e12529af2c',refs)
    reliability=c.load(rel_path);fit['reliability']=x.tensor(reliability['normalized_weight']);fit['reliability_raw']=x.tensor(reliability['reliability'])
    fit['shift']=x.tensor(ctx['shifts']['fit'])
    truth=c.load(r.SOURCE/'truth/fit.npz');np.testing.assert_array_equal(truth['perts'],ctx['perts']['fit'])
    fit['global_truth']=x.tensor(truth['historical'].astype(np.float32))
    shift_path=x.cloud_file(r.CALIBRATED,'shift_100.npz',refs,'cloud_results.ref.json');shift=c.load(shift_path)
    return ctx,fit,episodes,assets,keys,shift,refs


def make_model(seed,arm,fit,assets,refs):
    a.register();cfg=r.ARMS[parent.ARM].copy()
    model=r.model_for(seed,cfg,fit)
    path=x.cloud_file(root_for(seed),f'{parent.ARM}/s{seed}/model.pt',refs,'cloud_results.ref.json')
    model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state_dict'])
    model.core=TypedResponseCore(model.core,assets,*ARMS[arm])
    if arm.endswith('_frozen'):
        model.requires_grad_(False)
        for active,p in zip(model.core.active,model.core.projections):p.requires_grad_(active)
        model.core.eta.requires_grad_(model.core.use_ag)
    return model,cfg,path


def groups_for(named):
    result=defaultdict(list)
    for i,(name,p) in enumerate(named):
        if name.startswith('core.projections.'):
            key='relation/'+RELATIONS[int(name.split('.')[-1])]
        elif name=='core.eta':key='AG_strength'
        elif name.startswith('core.base.student.'):key='student'
        elif name.startswith('core.base.text_projection.'):key='GenePT'
        elif name.startswith('core.base.graph_input.'):key='graph_input'
        elif name.startswith('core.base.msg.'):key='base_message'
        else:key=name
        result[key].append(i)
    return dict(result)


def grad_stats(grads,named,groups):
    total=math.sqrt(sum(float(g.detach().double().square().sum()) for g in grads if g is not None))
    rows={}
    for key,ix in groups.items():
        g=math.sqrt(sum(float(grads[i].detach().double().square().sum()) for i in ix if grads[i] is not None))
        p=math.sqrt(sum(float(named[i][1].detach().double().square().sum()) for i in ix))
        num=sum(named[i][1].numel() for i in ix)
        rows[key]=dict(norm=g,rms=g/math.sqrt(num),parameter_norm=p,relative_norm=g/p if p>1e-12 else None,
                       fraction_of_total_norm=g/total if total else 0.)
        if num==1:
            rows[key]['signed_gradient']=float(grads[ix[0]]) if grads[ix[0]] is not None else None
            rows[key]['parameter_value']=float(named[ix[0]][1].detach())
    return dict(total_norm=total,groups=rows)


def activation_stats(records,save_path=None):
    result=[];arrays={}
    for k,record in enumerate(records):
        row={}
        base=float(record['original'].detach().norm())
        for name,value in record.items():
            entry=tensor_stats(value)
            if value.grad is not None:
                entry['gradient']=tensor_stats(value.grad)
                entry['sensitivity_norm_ratio']=float(value.grad.norm())/max(float(value.detach().norm()),1e-12)
                entry['gradient_times_input_rms']=float((value.grad*value.detach()).square().mean().sqrt())
            if name in ('seed_message','text_message','message','residual','ag_support','ag_multiplier'):
                entry['relations']={rel:tensor_stats(value[:,i]) for i,rel in enumerate(RELATIONS)}
                for i,rel in enumerate(RELATIONS):
                    if value.grad is not None:entry['relations'][rel]['gradient']=tensor_stats(value.grad[:,i])
                    if name=='residual':entry['relations'][rel]['relative_to_base_norm']=float(value[:,i].detach().norm())/max(base,1e-12)
            if name in ('ag_edge_logit','ag_support','ag_multiplier'):
                active=record['ag_available']
                if active.any():
                    entry['active_edges']=tensor_stats(value[active])
                    entry['active_edge_count']=int(active.sum())
                    if value.grad is not None:entry['active_edges']['gradient']=tensor_stats(value.grad[active])
                    if name=='ag_edge_logit':entry['active_edges']['abs_logit_over5_fraction']=float((value[active].abs()>5).float().mean())
            if name.startswith('ag_') and value.ndim==2 and value.shape[1]==306:
                # All 306 channels retained in the receipt, including unused states.
                v=value.detach();arrays[f'pass{k}_{name}_rms']=v.square().mean(0).sqrt().cpu().numpy()
                arrays[f'pass{k}_{name}_max']=v.abs().amax(0).cpu().numpy()
                if value.grad is not None:
                    arrays[f'pass{k}_{name}_grad_rms']=value.grad.square().mean(0).sqrt().cpu().numpy()
                    arrays[f'pass{k}_{name}_grad_max']=value.grad.abs().amax(0).cpu().numpy()
                    arrays[f'pass{k}_{name}_grad_times_input_rms']=(value.grad*v).square().mean(0).sqrt().cpu().numpy()
            row[name]=entry
        result.append(row)
    if save_path is not None and arrays:c.save(save_path,**arrays)
    return result


def diagnostics(model,ctx,fit,keys,episodes,idx,cfg,epoch,folder):
    model.eval();model.core.capture=True;model.core.records=[]
    hidden=episodes.hide(idx,torch.Generator(device='cuda').manual_seed(124991))
    loss,parts,_,_=r.objective(model,ctx,fit,keys,idx,episodes,hidden,cfg)
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for _,p in named]
    groups=groups_for(named);per_loss={}
    for name,term in parts.items():
        grads=torch.autograd.grad(term,params,retain_graph=True,allow_unused=True) if term.requires_grad else [None]*len(params)
        per_loss[name]=grad_stats(grads,named,groups)
        if name in ('alignment','reconstruction'):
            for j,(pn,_) in enumerate(named):
                if pn in ('matrix','log_temperature','log_family_interaction_ratio'):
                    assert grads[j] is None or float(grads[j].abs().max())==0.,(name,pn)
    # autograd.grad can populate retained activation grads: clear before total.
    for record in model.core.records:
        for value in record.values():
            if value.requires_grad:value.grad=None
    model.zero_grad(set_to_none=True);loss.backward()
    activation=activation_stats(model.core.records,folder/f'channels_epoch{epoch}.npz')
    record=dict(epoch=epoch,losses={k:float(v.detach()) for k,v in parts.items()},per_loss=per_loss,
        total=grad_stats([p.grad for p in params],named,groups),activations=activation,eta=float(model.core.eta),
        contexts=['withheld_retrieval_query','ordinary_LOO_FIT_auxiliary'],frozen_AG_gradients_are_sensitivities=True)
    model.zero_grad(set_to_none=True);model.core.records=[];model.core.capture=False
    return record


def preflight(args):
    ctx,fit,episode,assets,keys,shift,refs=load_context(args.out)
    idx=torch.arange(64,device='cuda');hidden=episode.hide(idx,torch.Generator(device='cuda').manual_seed(773))
    before=episode.build(idx,hidden);altered=episode.values.clone();altered[hidden]+=1000.
    after=episode.build(idx,hidden,altered)
    for k in before:torch.testing.assert_close(before[k],after[k],rtol=0,atol=0)
    # The ordinary auxiliary is leave-one-query-out, not hidden-batch training.
    for q in (0,733,1702):
        ix=torch.tensor([q],device='cuda');bad=episode.values.clone();bad[q]-=1000
        aa=episode.build(ix);bb=episode.build(ix,values=bad)
        for k in aa:torch.testing.assert_close(aa[k],bb[k],rtol=0,atol=0)
    # Independently recompute KNN seeds by masking the full donor axis.
    roots=assets['roots']['fit'][idx[:3]];nodes=assets['neighbors'][roots]
    logits=episode.similarity[nodes].clone();logits.masked_fill_(hidden[None,None],-torch.inf)
    direct=logits.topk(16,dim=-1)
    proxy=((direct.values/.18).softmax(-1)[...,None]*episode.values[direct.indices]).sum(-2)
    observed=before['rel_observed'][:3];row=episode.row[nodes]
    expected=torch.where(observed[...,None],episode.values[row.clamp_min(0)],proxy)
    torch.testing.assert_close(expected,before['rel_seed'][:3],rtol=1e-6,atol=1e-6)
    # Empty neighborhoods have exactly zero messages, including unknown/padded nodes.
    empty=assets['weights'].sum(-1)==0
    assert (assets['weights'][empty]==0).all()
    models=[]
    for seed in args.seeds:
        model,cfg,path=make_model(seed,'grn_ag_depmap',fit,assets,refs);model.eval()
        model.core.capture=False
        pred=a.current_predictions(model,ctx,keys,shift)
        for s in ('tune','hold'):
            saved=c.load(x.cloud_file(root_for(seed),f'{parent.ARM}/s{seed}/current_policy/{s}.npz',refs,'cloud_results.ref.json'))
            for k in saved:np.testing.assert_array_equal(pred[s][k],saved[k],err_msg=k)
        model.core.records=[];model.core.capture=False
        if seed==args.seeds[0]:
            # Zero output matrices must learn immediately; eta should acquire a
            # nonzero derivative after a single projection update.
            loss,_,_,_=r.objective(model,ctx,fit,keys,idx,episode,hidden,cfg)
            loss.backward()
            projection_gradients=[float(w.grad.norm()) for w in model.core.projections]
            assert all(v>0 and np.isfinite(v) for v in projection_gradients),projection_gradients
            assert float(model.core.eta.grad)==0.
            with torch.no_grad():
                for w in model.core.projections:w.add_(w.grad,alpha=-.001)
            model.zero_grad(set_to_none=True)
            loss,_,_,_=r.objective(model,ctx,fit,keys,idx,episode,hidden,cfg)
            loss.backward();eta_after_projection_gradient=float(model.core.eta.grad)
            assert np.isfinite(eta_after_projection_gradient) and eta_after_projection_gradient!=0.
            model.zero_grad(set_to_none=True)
            # Original degree denominator preserves modulation on singleton rows.
            weight=assets['weights'][:,:6];available=assets['ag_pair'][:,:6]>=0
            singles=((weight>0).sum(-1)==1)&available.any(-1)
            assert singles.any()
            assert torch.all((weight*(1+.2*available*.5)).sum(-1)[singles]>1.)
            assert torch.equal((1+.2*available.to(weight)*.5)[~available],torch.ones_like(weight[~available]))
        # Nonzero test projections ensure poison checks exercise every added path.
        with torch.no_grad():
            for w in model.core.projections:w.copy_(torch.eye(64,device='cuda')*.01)
            model.core.eta.fill_(.2)
            qa=model.query(ctx['student_features']['fit'][idx],before)
            qb=model.query(ctx['student_features']['fit'][idx],after)
            torch.testing.assert_close(qa,qb,rtol=0,atol=0)
        models.append(dict(seed=seed,checkpoint_sha256=c.base.sha(path),initial_prediction_error=0.))
        del model;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'preflight.json',dict(verified=True,models=models,excluded_response_poison_invariance=True,
        ordinary_auxiliary_query_poison_invariance=True,fast_KNN_matches_direct=True,initial_prediction_error=0.,
        projection_gradients_at_zero=projection_gradients,eta_gradient_after_projection_update=eta_after_projection_gradient,
        singleton_modulation_preserved=True,directed_AG_pairing_verified=True,
        note='Auxiliary retains existing ordinary FIT LOO contract; retrieval uses shared 20% mask',input_hashes=refs))
    emit('PREFLIGHT',dict(verified=True,models=models))


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    if args.assets_from:
        src=args.assets_from/'assets'
        receipt=c.panel.read_json(src/'asset_receipt.json')
        assert c.base.sha(src/'relations.pt')==receipt['relations_sha256']
        for path,sha in receipt['input_hashes'].items():assert c.base.sha(Path(path))==sha,path
        shutil.copytree(src,args.out/'assets')
    else:build_assets(args)
    preflight(args)
    ctx,fit,episode,assets,keys,shift,refs=load_context(args.out)
    definitions=r.family_definitions();results=[]
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        baseline='Interaction112 + farthest192 teacher; three independent students',epochs=8,arms=args.arms,seeds=args.seeds,
        learning_rate=.0003,optimizer='AdamW reset in every arm; existing metric0.3/temp0.1/balance30 multipliers',
        eta='Projected nonnegative; initial0; same0.0003 rate, no weight decay',
        AG_gate='1 + eta * available * sigmoid(standardized protein binding)',policy=a.POLICY,
        split=dict(fit=1703,tune=82,hold=272),teacher_retrained=False,scorer_changed=False,no_ensemble=True,
        stop_policy='Nonfinite immediate; total norm>max(50,20*initial) or relation/base output norm>10 for3 successive steps',
        decision='TUNE primary; HOLD near-tie choice allowed as requested; HOLD is development',
        initial_metrics='Archived baseline scored separately from matched continued control'))
    c.write(args.out/'trainable_scope.json',{arm:('New relation projections and eta only' if arm.endswith('_frozen')
        else 'Existing student/scorer and active new relation projections/eta') for arm in args.arms})
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(132161))[:128]
    for seed in args.seeds:
        for arm in args.arms:
            start_time=time.time();folder=args.out/arm/f's{seed}';folder.mkdir(parents=True)
            c.base.seed_all(seed+910000)
            model,cfg,initial=make_model(seed,arm,fit,assets,refs)
            opt=r.b.optimizer(model,True)
            if model.core.eta.requires_grad:
                opt.add_param_group(dict(params=[model.core.eta],lr=.0003,multiplier=1.,weight_decay=0.))
            for group in opt.param_groups:group['lr']=.0003*group['multiplier']
            named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];groups=groups_for(named)
            # Independent streams and constructor RNG isolation preserve paired input draws.
            torch.manual_seed(seed+910000);torch.cuda.manual_seed_all(seed+910000)
            order_gen=torch.Generator(device='cuda').manual_seed(seed+910029)
            hide_gen=torch.Generator(device='cuda').manual_seed(seed+917441)
            diags=[diagnostics(model,ctx,fit,keys,episode,idx,cfg,0,folder)]
            initial_norm=diags[0]['total']['total_norm'];history=[];step_rows=[];spikes=0;failed=None
            c.write(folder/'diagnostics.json',diags)
            for epoch in range(1,9):
                model.train();order=torch.randperm(len(keys),device='cuda',generator=order_gen);sums={};norms=[]
                for step,start in enumerate(range(0,len(keys),128)):
                    ix=order[start:start+128];hidden=r.hide_for(episode,ix,hide_gen,cfg)
                    model.core.capture=step==0;model.core.records=[];model.core.watch=[]
                    loss,parts,_,weights=r.objective(model,ctx,fit,keys,ix,episode,hidden,cfg)
                    opt.zero_grad(set_to_none=True);loss.backward()
                    gs=grad_stats([p.grad for _,p in named],named,groups);norm=gs['total_norm'];norms.append(norm)
                    activ=activation_stats(model.core.records,folder/f'channels_training_epoch{epoch}.npz') if step==0 else None
                    relative=max(v for record in model.core.watch for v in record['residual_to_base'])
                    finite=np.isfinite(norm) and all(record['finite'] for record in model.core.watch)
                    spikes=spikes+1 if norm>max(50.,20*initial_norm) or relative>10 else 0
                    row=dict(epoch=epoch,step=step,gradient=gs,eta_before=float(model.core.eta),
                             clipping_factor=min(1.,5./max(norm,1e-30)),activations=activ,
                             magnitude_watch=model.core.watch,
                             hidden_donor_max=float(weights[:,hidden].abs().max()))
                    if not finite or spikes>=3:
                        failed=dict(reason='gradient_or_magnitude_guard',**row);c.write(folder/'stopped.json',failed);break
                    before=[p.detach().clone() for _,p in named] if step==0 else None
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();model.core.constrain()
                    row['eta_after']=float(model.core.eta)
                    if before is not None:row['updates']=grad_stats([p.detach()-v for (_,p),v in zip(named,before)],named,groups)
                    step_rows.append(row);model.core.records=[];model.core.capture=False
                    for key,value in parts.items():sums[key]=sums.get(key,0.)+len(ix)*float(value.detach())
                c.write(folder/'step_gradients.json',step_rows)
                if failed:break
                history.append(dict(epoch=epoch,losses={k:v/len(keys) for k,v in sums.items()},max_gradient_norm=max(norms),eta=float(model.core.eta)))
                if epoch in (1,4,8):
                    diags.append(diagnostics(model,ctx,fit,keys,episode,idx,cfg,epoch,folder));c.write(folder/'diagnostics.json',diags)
                c.write(folder/'history.json',history)
                emit('EPOCH',dict(arm=arm,seed=seed,**history[-1]))
            if failed:
                results.append(dict(arm=arm,seed=seed,failed=True,reason=failed['reason']));c.write(args.out/'results.json',results)
                del model,opt;gc.collect();torch.cuda.empty_cache();continue
            model.eval();model.core.capture=False;model.core.records=[]
            torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),epoch=8,
                       seed=seed,arm=arm,config=cfg),folder/'model.pt')
            predictions=a.current_predictions(model,ctx,keys,shift)
            for s in x.SPLITS:c.save(folder/f'{s}.npz',**predictions[s])
            metric=r.scores(folder,predictions,seed,definitions)
            row=dict(arm=arm,seed=seed,**metric,eta=float(model.core.eta),seconds=time.time()-start_time,
                     checkpoint_sha256=c.base.sha(folder/'model.pt'),asset_sha256=c.base.sha(args.out/'assets/relations.pt'),
                     initial_checkpoint_sha256=c.base.sha(initial),teacher_keys_sha256=c.base.sha(parent.PARENT/'teacher_cell_farthest192/keys.npz'),
                     prediction_sha256={s:c.base.sha(folder/f'{s}.npz') for s in x.SPLITS},failed=False)
            c.write(folder/'result.json',row);results.append(row);c.write(args.out/'results.json',results);emit('RESULT',row)
            del model,opt,predictions;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'input_references.json',refs)
    summarize(args)


def summarize(args):
    rows=c.panel.read_json(args.out/'results.json');ok=[v for v in rows if not v['failed']]
    controls={v['seed']:v for v in ok if v['arm']=='control'}
    summary={}
    for arm in sorted({v['arm'] for v in ok}):
        items=[v for v in ok if v['arm']==arm]
        summary[arm]=dict(seeds=[v['seed'] for v in items],
            **{s+'_PD':float(np.mean([v[s+'_PD'] for v in items])) for s in ('tune','hold')},
            **{s+'_delta_continued_control':float(np.mean([v[s+'_PD']-controls[v['seed']][s+'_PD'] for v in items]))
               for s in ('tune','hold') if all(v['seed'] in controls for v in items)})
    c.write(args.out/'summary.json',dict(arms=summary,rows=rows,no_ensemble=True,teacher_fixed=True))
    emit('SUMMARY',summary)


@torch.no_grad()
def verify(args):
    ctx,fit,episode,assets,keys,shift,refs=load_context(args.out)
    pre=c.panel.read_json(args.out/'preflight.json');assert pre['verified']
    for path,sha in c.panel.read_json(args.out/'assets/asset_receipt.json')['input_hashes'].items():
        assert c.base.sha(Path(path))==sha,path
    for path,sha in c.panel.read_json(args.out/'input_references.json').items():assert c.base.sha(Path(path))==sha,path
    checked=0
    for row in c.panel.read_json(args.out/'results.json'):
        if row['failed']:continue
        folder=args.out/row['arm']/f"s{row['seed']}"
        model,_,_=make_model(row['seed'],row['arm'],fit,assets,refs)
        assert c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=True)['state_dict']);model.eval()
        if row['arm'].endswith('_frozen'):
            old=torch.load(root_for(row['seed'])/parent.ARM/f"s{row['seed']}"/'model.pt',map_location='cuda',weights_only=True)['state_dict']
            state=model.state_dict()
            for name,value in old.items():
                new_name='core.base.'+name[5:] if name.startswith('core.') else name
                torch.testing.assert_close(state[new_name],value,rtol=0,atol=0)
        pred=a.current_predictions(model,ctx,keys,shift)
        for s in x.SPLITS:
            assert c.base.sha(folder/f'{s}.npz')==row['prediction_sha256'][s]
            saved=c.load(folder/f'{s}.npz')
            for key,value in saved.items():np.testing.assert_array_equal(pred[s][key],value)
        for s in ('tune','hold'):
            score=float(c.panel.pearson_delta(pred[s]['gene_delta'],c.load(r.SOURCE/'truth'/f'{s}.npz')['historical']))
            assert score==row[s+'_PD']
        checked+=1;del model;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'runner_verification.json',dict(verified=True,checkpoints=checked,exact_prediction_replay_error=0.,
        assets_sha256=c.base.sha(args.out/'assets/relations.pt'),preflight_passed=True,no_ensemble=True))
    emit('VERIFIED',dict(checkpoints=checked))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('run','verify'))
    p.add_argument('--out',type=Path,required=True);p.add_argument('--assets-from',type=Path)
    p.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS)[:6])
    p.add_argument('--seeds',nargs='+',type=int,default=[123460]);args=p.parse_args()
    assert os.environ.get('GITHUB_ACTIONS')=='true' and socket.gethostname()=='mantra-rico-l4'
    assert torch.cuda.is_available();stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False)
    c.base.seed_all(123460)
    globals()[args.phase](args)


if __name__=='__main__':main()
