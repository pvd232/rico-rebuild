"""Direct304 identity metric with matched controls and FIT gradient diagnostics."""
from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.domain.direct_identity_metric import DirectIdentityMetricStudent
from rico.experiments.archive import direct_mil_metric_distillation as previous

recipe, stage, c = previous.recipe, previous.stage, previous.c
SOURCE, CALIBRATED, SEED = previous.SOURCE, previous.CALIBRATED, previous.SEED
ARMS = ('baseline192', 'direct304_lr003', 'direct304_lr01')
RATES = {'baseline192':.03, 'direct304_lr003':.03, 'direct304_lr01':.1,
         'direct304_lr03':.3, 'direct304_lr1':1.}
FIRST_RUN = stage.ROOT/'direct_mil_direct304/36545885541-1'


def model_for(arm):
    if arm == 'baseline192':
        return recipe.TransferStudent(SOURCE, SEED, True)
    core = stage.initialize(SOURCE, SEED, 'graph_genept')
    del core.metric
    del core.metric_origin
    model = DirectIdentityMetricStudent(core)
    assert not any('metric' in n for n,_ in model.named_parameters())
    return model


def optimizer(model, arm):
    if arm == 'baseline192':
        return previous.calibration.optimizer(model,.3)
    return torch.optim.AdamW([
        dict(params=list(model.core.student.parameters())+model.core.graph_parameters(),
             lr=.001,weight_decay=.0001,multiplier=1.),
        dict(params=[model.matrix],lr=.001*RATES[arm],weight_decay=0.,multiplier=RATES[arm]),
        dict(params=[model.log_temperature],lr=.0001,weight_decay=0.,multiplier=.1)],fused=True)


def loss(model,ctx,fit,keys,idx,episode,hidden):
    if model.matrix.shape[0] == 192:
        return recipe.student_loss(model,ctx,fit,keys,idx,episode,hidden)
    features = ctx['student_features']['fit']
    query = model.query(features[idx],episode.build(idx,hidden))
    pred,weights = model.retrieve(query,features[idx],features,keys,fit['memory'],idx,hidden)
    assert float(weights[:,hidden].abs().max()) == 0.
    full = model.query(features,ctx['graph']['fit'])
    parts = dict(coefficient=F.mse_loss(pred,fit['memory'][idx]),
        correlation=.2*(1-c.base.rowcorr_t(pred,fit['memory'][idx]).mean()),
        alignment=1-F.cosine_similarity(query,keys[idx],dim=1).mean(),
        metric_regularization=model.penalty(),
        reconstruction=.1*recipe.varpro(full,(fit['memory']-fit['mean'])/fit['std']))
    return sum(parts.values()),parts


def scalar_norm(values):
    return float(sum(v.detach().double().square().sum() for v in values).sqrt())


def parameter_groups(named):
    groups = {}
    for i,(name,_) in enumerate(named):
        if name.startswith('core.student.'): group='student'
        elif name.startswith('core.graph_input.'): group='graph_input'
        elif name.startswith('core.msg.'): group='graph_message'
        elif name.startswith('core.text_projection.'): group='GenePT'
        elif name=='core.alpha_logit': group='graph_mix'
        elif name.startswith('core.metric.'): group='H'
        else: group=name
        groups.setdefault(group,[]).append(i)
    return groups


def group_stats(values, named, groups):
    result={}
    for name,indices in groups.items():
        n=sum(named[i][1].numel() for i in indices)
        norm=scalar_norm([values[i] for i in indices])
        weight=scalar_norm([named[i][1] for i in indices])
        result[name]=dict(norm=norm,rms=norm/math.sqrt(n),parameter_norm=weight,
                          relative_norm=norm/weight if weight>1e-12 else None)
    return result


def cosine(a,b,indices):
    norm=scalar_norm([a[i] for i in indices])*scalar_norm([b[i] for i in indices])
    return float(sum((a[i].double()*b[i].double()).sum() for i in indices)/norm) if norm>1e-20 else None


def blocks(model):
    return ({'response':slice(0,128),'family':slice(128,192),'interaction':slice(192,304)}
            if model.matrix.shape[0]==304 else {'response':slice(0,128),'projected_biology':slice(128,192)})


def matrix_stats(value, model):
    return {name:dict(norm=float(value[:,sl].norm()),rms=float(value[:,sl].square().mean().sqrt()))
            for name,sl in blocks(model).items()}


def diagnostic(model,ctx,fit,keys,idx,episode,epoch):
    training=model.training;model.eval()
    hidden=episode.hide(idx,torch.Generator(device='cuda').manual_seed(SEED+8871))
    total,parts=loss(model,ctx,fit,keys,idx,episode,hidden)
    named=list(model.named_parameters());params=[p for _,p in named];groups=parameter_groups(named)
    gradients={}
    for term,value in parts.items():
        grads=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
        gradients[term]=[torch.zeros_like(p) if g is None else g.detach() for p,g in zip(params,grads)]
    gradients['response']=[a+b for a,b in zip(gradients['coefficient'],gradients['correlation'])]
    gradients['regularization']=[a+b for a,b in zip(gradients['metric_regularization'],
        gradients.get('biology_regularization',[torch.zeros_like(p) for p in params]))]
    gradients['total']=[sum(gradients[k][i] for k in parts) for i in range(len(params))]
    matrix_index=next(i for i,(n,_) in enumerate(named) if n=='matrix')
    conflicts={}
    for group in ('student','matrix','H'):
        if group in groups:
            conflicts[group]={name:cosine(gradients['response'],gradients[name],groups[group])
                              for name in ('alignment','reconstruction','regularization')}
    result=dict(epoch=epoch,losses={k:float(v.detach()) for k,v in parts.items()},
        total_loss=float(total.detach()),gradients={k:group_stats(g,named,groups) for k,g in gradients.items()},
        W_column_gradients={k:matrix_stats(g[matrix_index],model) for k,g in gradients.items()},
        response_gradient_cosines=conflicts,
        metric_regularization_to_response_gradient=(float(gradients['regularization'][matrix_index].norm())/
             max(float(gradients['response'][matrix_index].norm()),1e-30)))
    features=ctx['student_features']['fit']
    with torch.no_grad(): q=model.query(features[idx],episode.build(idx,hidden))
    response=q.detach().requires_grad_();identity=features[idx].detach().clone().requires_grad_()
    pred,_=model.retrieve(response,identity,features,keys,fit['memory'],idx,hidden)
    obj=F.mse_loss(pred,fit['memory'][idx])+.2*(1-c.base.rowcorr_t(pred,fit['memory'][idx]).mean())
    gr,gi=torch.autograd.grad(obj,(response,identity))
    result['scorer_input_gradient_rms']={
        'response':float(gr.square().mean().sqrt()),'family':float(gi[:,:64].square().mean().sqrt()),
        'interaction':float(gi[:,64:].square().mean().sqrt())}
    with torch.no_grad():
        w=model.matrix;gram=w.T@w;singular=torch.linalg.svdvals(w.double());mass=singular.square()/singular.square().sum()
        result['geometry']=dict(W_column_magnitudes=matrix_stats(w,model),
            singular_min=float(singular.min()),singular_max=float(singular.max()),
            singular_values=singular.cpu().tolist(),
            condition_number=float(singular.max()/singular.min().clamp_min(1e-30)),
            effective_rank=float((-(mass*mass.clamp_min(1e-30).log()).sum()).exp()),
            W_change_norm=float((w-model.eye).norm()),temperature=float(model.log_temperature.exp()),
            Gram_cross_block_norms={a+'_'+b:float(gram[sa,sb].norm())
                for i,(a,sa) in enumerate(blocks(model).items()) for j,(b,sb) in enumerate(blocks(model).items()) if i<j})
        h=features[idx];normalized_response=F.normalize(q,dim=1)
        if w.shape[0]==304:
            bio=F.normalize(h,dim=1)
            family=F.linear(bio[:,:64],w[:,128:192]);interaction=F.linear(bio[:,64:],w[:,192:])
        else:
            projection=model.core.metric.weight
            denominator=F.linear(h,projection).norm(dim=1,keepdim=True).clamp_min(1e-12)
            family=F.linear(F.linear(h[:,:64],projection[:,:64])/denominator,w[:,128:])
            interaction=F.linear(F.linear(h[:,64:],projection[:,64:])/denominator,w[:,128:])
        components=dict(response=F.linear(normalized_response,w[:,:128]),family=family,interaction=interaction)
        result['pre_normalization_components']={k:dict(mean_norm=float(v.norm(dim=1).mean()),
            mean_squared_norm=float(v.square().sum(1).mean())) for k,v in components.items()}
        result['component_cross_inner_products']={a+'_'+b:float((va*vb).sum(1).mean())
            for i,(a,va) in enumerate(components.items()) for j,(b,vb) in enumerate(components.items()) if i<j}
        _,weights=model.retrieve(q,h,features,keys,fit['memory'],idx,hidden)
        entropy=-(weights*weights.clamp_min(1e-30).log()).sum(1)
        result['donors']=dict(effective_count=float(entropy.exp().mean()),top1_mass=float(weights.max(1).values.mean()),
            top10_mass=float(weights.topk(10,dim=1).values.sum(1).mean()),hidden_weight_max=float(weights[:,hidden].abs().max()))
        permutation=torch.randperm(len(idx),device='cuda',generator=torch.Generator(device='cuda').manual_seed(SEED+112))
        sensitivity={}
        for block in ('response','family','interaction'):
            qq=q;xx=h.clone()
            if block=='response':qq=q[permutation]
            elif block=='family':xx[:,:64]=h[permutation,:64]
            else:xx[:,64:]=h[permutation,64:]
            _,changed=model.retrieve(qq,xx,features,keys,fit['memory'],idx,hidden)
            sensitivity[block]=float(.5*(weights-changed).abs().sum(1).mean())
        result['scorer_only_permutation_TV']=sensitivity
        result['raw_teacher_alignment']=float(F.cosine_similarity(q,keys[idx],dim=1).mean())
    model.train(training)
    return result


def prepare(args):
    args.out.mkdir(parents=True,exist_ok=False)
    if args.fast_metric:
        assert c.panel.read_json(FIRST_RUN/'runner_verification.json')['baseline_model_optimizer_predictions_exact']
        assert c.panel.read_json(FIRST_RUN/'cloud_results.ref.json')['all_cloud_files_verified']
    c.write(args.out/'input_references.json',dict(files=previous.hashes(),
        baseline_receipt=c.panel.read_json(previous.PIN),baseline_receipt_sha256=c.base.sha(previous.PIN)))
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],github_run_id=os.environ['GITHUB_RUN_ID'],
        arms=ARMS,matrix_rates={k:RATES[k] for k in ARMS},teacher_epochs=25,student_epochs=16,seed=SEED,
        architecture='Direct normalized response128 + jointly normalized full biological176 -> shared W304 -> normalize',
        removed=['H176->64','H Family64 initialization anchor','H optimizer group'],
        neutral_initialization='W=I304; initial response and total biology norms equal; no separate family/interaction weights',
        regularization='0.1*||W.T W-I304||^2/304, same per-column convention as original full metric',
        fixed='Teacher keys,student/GNN initialization,raw-cosine distillation,coherent20% withholding,VarPro,all data/normalization/readout',
        selection='Highest TUNE among direct304 arms at fixed16, freeze before HOLD; baseline is comparator, not architecture veto',
        goal='Remove the projection/anchor while seeking parity; a positive lift is not required to justify the architecture',
        diagnostics='Each epoch fixed FIT128 and hidden mask; per-loss gradients/norms/conflicts, actual first-step updates, input/component magnitudes, singular spectrum, donor concentration and block permutation sensitivity',
        FIT_only=True,HOLD_is_independent_test=False,no_teacher_retraining=True,
        adaptive_followup_to='36545885541' if args.fast_metric else None,
        followup_informed_by_prior_HOLD_and_FIT_diagnostics=args.fast_metric,
        baseline_control_source=str(FIRST_RUN) if args.fast_metric else None))
    recipe.emit('PREPARED',{'arms':len(ARMS),'cached_teacher':True})


def preflight(args):
    ctx,fit,keys,episode=previous.load();baseline=model_for('baseline192');model=model_for('direct304_lr003')
    features=ctx['student_features']['fit'];idx=torch.arange(128,device='cuda')
    graph={k:v[idx] for k,v in ctx['graph']['fit'].items()}
    with torch.no_grad():
        old=baseline.query(features[idx],graph);new=model.query(features[idx],graph)
        assert torch.equal(old,new),'Student/GNN initialization changed'
        expected=F.normalize(torch.cat((F.normalize(new,dim=1),F.normalize(features[idx],dim=1)),1),dim=1)
        torch.testing.assert_close(model.embed(new,features[idx]),expected,atol=1e-7,rtol=1e-6)
    assert model.matrix.shape==(304,304) and not hasattr(model.core,'metric')
    assert not hasattr(model.core,'metric_origin') and not keys.requires_grad
    opt=optimizer(model,'direct304_lr003')
    assert sum(len(g['params']) for g in opt.param_groups)==len(list(model.parameters()))
    assert len({id(p) for g in opt.param_groups for p in g['params']})==len(list(model.parameters()))
    hidden=episode.hide(idx,torch.Generator(device='cuda').manual_seed(SEED+8871))
    poison=episode.values.clone();poison[hidden]+=1000.
    assert torch.equal(episode.build(idx,hidden)['seed'],episode.build(idx,hidden,poison)['seed'])
    diag=diagnostic(model,ctx,fit,keys,idx,episode,0)
    assert all(p.grad is None for p in model.parameters()),'Diagnostics mutated .grad'
    assert diag['W_column_gradients']['response']['interaction']['norm']>0
    assert diag['scorer_input_gradient_rms']['interaction']>0
    assert diag['donors']['hidden_weight_max']==0
    for _ in range(3):
        total,_=loss(model,ctx,fit,keys,idx,episode,hidden);opt.zero_grad(set_to_none=True);total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
    assert float(model.core.msg.weight.grad.norm())>0 and float(model.core.text_projection.weight.grad.norm())>0
    value=model.penalty();actual,=torch.autograd.grad(value,model.matrix)
    expected=.4*model.matrix@(model.matrix.T@model.matrix-model.eye)/304
    penalty_error=float((actual-expected).abs().max());assert penalty_error<1e-6
    c.write(args.out/'preflight.json',dict(verified=True,query_initialization_exact=True,
        H_absent=True,H_anchor_absent=True,all_parameters_in_optimizer_once=True,
        interaction_retrieval_gradient_nonzero=True,diagnostics_do_not_mutate_grads=True,
        hidden_donor_mutation_invariant=True,graph_GenePT_gradients_nonzero_after_warmup=True,
        Gram_gradient_max_error=penalty_error))
    c.write(args.out/'initial_input_magnitudes.json',{name:dict(dims=x.shape[1],rms=float(x.square().mean().sqrt()),
        mean_row_norm=float(x.norm(dim=1).mean()),zero_row_fraction=float((x.norm(dim=1)<1e-12).float().mean()))
        for name,x in dict(family=features[:,:64],interaction=features[:,64:],full_identity=features).items()})
    recipe.emit('PREFLIGHT',c.panel.read_json(args.out/'preflight.json'))


def record(args,model,opt,ctx,keys,arm,diag):
    folder=args.out/'arms'/arm/'epoch16';folder.mkdir(parents=True)
    torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),
        arm=arm,seed=SEED,epoch=16,matrix_dim=model.matrix.shape[0]),folder/'model.pt')
    predictions=recipe.predict(model,ctx,keys)
    for split in stage.SPLITS:c.save(folder/(split+'.npz'),**predictions[split])
    if arm=='baseline192':
        old=CALIBRATED/'arms/teacher25_H0p3/epoch16'
        saved=torch.load(old/'model.pt',map_location='cpu',weights_only=True)
        assert previous.calibration.equal(model.state_dict(),saved['state_dict'])
        assert previous.calibration.equal(opt.state_dict(),saved['optimizer'])
        for split in stage.SPLITS:
            for name,value in c.load(old/(split+'.npz')).items():np.testing.assert_array_equal(predictions[split][name],value)
    truth=c.load(SOURCE/'active/parent/labels/tune.npz')
    np.testing.assert_array_equal(truth['perts'],predictions['tune']['perts'])
    row=dict(arm=arm,matrix_dim=model.matrix.shape[0],matrix_rate=RATES[arm],student_epochs=16,
        parameters=sum(p.numel() for p in model.parameters()),
        TUNE_PD=float(c.panel.pearson_delta(predictions['tune']['gene_delta'],truth['gene_delta'])),
        FIT_raw_alignment=float(F.cosine_similarity(torch.as_tensor(predictions['fit']['student_query'],device='cuda'),keys).mean()),
        model_path=str((folder/'model.pt').relative_to(args.out)),checkpoint_sha256=c.base.sha(folder/'model.pt'),
        prediction_sha256={s:c.base.sha(folder/(s+'.npz')) for s in stage.SPLITS},
        teacher_keys_sha256=c.base.sha(CALIBRATED/'teacher25/keys.npz'),
        baseline_training_exact=arm=='baseline192',final_diagnostic=diag)
    if arm=='baseline192':assert abs(row['TUNE_PD']-previous.BASELINE_TUNE)<1e-12
    c.write(folder/'prediction_freeze.json',row)
    recipe.emit('TUNE_CHECKPOINT',{k:row[k] for k in ('arm','TUNE_PD','FIT_raw_alignment','parameters')})
    return row


def run(args):
    ctx,fit,keys,episode=previous.load();rows=[]
    probe=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(SEED+8701))[:128]
    c.write(args.out/'gradient_probe.json',dict(FIT_indices=probe.cpu().tolist(),mask_seed=SEED+8871,diagnostics_only=True))
    for arm in ARMS:
        model=model_for(arm);opt=optimizer(model,arm)
        gen=torch.Generator(device='cuda').manual_seed(SEED+29)
        episode_gen=torch.Generator(device='cuda').manual_seed(SEED+7441)
        folder=args.out/'arms'/arm;folder.mkdir(parents=True)
        history=[];diags=[diagnostic(model,ctx,fit,keys,probe,episode,0)]
        named=list(model.named_parameters());groups=parameter_groups(named)
        for epoch in range(1,17):
            lr=.001 if epoch<=8 else .0003
            for group in opt.param_groups:group['lr']=lr*group['multiplier']
            model.train();order=torch.randperm(len(keys),generator=gen,device='cuda');sums={};norms=[]
            for start in range(0,len(keys),128):
                idx=order[start:start+128];hidden=episode.hide(idx,episode_gen)
                total,parts=loss(model,ctx,fit,keys,idx,episode,hidden)
                opt.zero_grad(set_to_none=True);total.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);norms.append(float(norm))
                if start==0:before=[p.detach().clone() for _,p in named]
                opt.step()
                if start==0:
                    updates=[p.detach()-old for (_,p),old in zip(named,before)]
                    update=group_stats(updates,named,groups)
                    wi=next(i for i,(n,_) in enumerate(named) if n=='matrix')
                    matrix_update=matrix_stats(updates[wi],model)
                    del before,updates
                for k,v in parts.items():sums[k]=sums.get(k,0.)+len(idx)*float(v.detach())
            history.append(dict(epoch=epoch,lr=lr,matrix_lr=lr*RATES[arm],
                weighted_losses={k:v/len(keys) for k,v in sums.items()},
                preclip_gradient_norm_mean=sum(norms)/len(norms),preclip_gradient_norm_max=max(norms),
                clipped_steps=sum(n>5. for n in norms),steps=len(norms),
                first_step_parameter_updates=update,first_step_W_column_updates=matrix_update))
            diags.append(diagnostic(model,ctx,fit,keys,probe,episode,epoch))
            c.write(folder/'history.json',history);c.write(folder/'diagnostics.json',diags)
            if epoch in (1,8,16):recipe.emit('STUDENT',dict(arm=arm,epoch=epoch,
                loss=diags[-1]['total_loss'],W_condition=diags[-1]['geometry']['condition_number'],
                interaction_TV=diags[-1]['scorer_only_permutation_TV']['interaction']))
        rows.append(record(args,model,opt,ctx,keys,arm,diags[-1]));c.write(args.out/'tune_progress.json',rows)
        del model,opt;gc.collect();torch.cuda.empty_cache()
    selected=max([r for r in rows if r['matrix_dim']==304],key=lambda r:r['TUNE_PD'])
    c.write(args.out/'tune_selection.json',dict(selected=selected,selection_split='TUNE',
        selection_scope='Direct304 architecture only; baseline retained as comparator',HOLD_used=False))
    selection_sha=c.base.sha(args.out/'tune_selection.json')
    hold=c.load(SOURCE/'active/parent/labels/hold.npz')
    for row in rows:
        path=args.out/row['model_path'];pred=c.load(path.parent/'hold.npz')
        np.testing.assert_array_equal(pred['perts'],hold['perts'])
        row['HOLD_PD']=float(c.panel.pearson_delta(pred['gene_delta'],hold['gene_delta']))
        row['delta_HOLD']=row['HOLD_PD']-previous.BASELINE_HOLD
        row['delta_TUNE']=row['TUNE_PD']-previous.BASELINE_TUNE
        if row['arm']=='baseline192':assert abs(row['HOLD_PD']-previous.BASELINE_HOLD)<1e-12
        c.write(path.parent/'result.json',row)
        recipe.emit('RESULT',{k:row[k] for k in ('arm','TUNE_PD','HOLD_PD','delta_HOLD')})
    assert c.base.sha(args.out/'tune_selection.json')==selection_sha
    c.write(args.out/'results.json',rows)
    c.write(args.out/'summary.json',dict(selected=selected,selection_sha256=selection_sha,
        baseline=dict(TUNE_PD=previous.BASELINE_TUNE,HOLD_PD=previous.BASELINE_HOLD),
        architecture_goal='Remove H and its anchor; positive gain is not an adoption requirement',
        single_seed=True,number_of_arms=len(ARMS),production_pointers_changed=False,
        faster_metric_followup=args.fast_metric))


def verify(args):
    assert previous.hashes()==c.panel.read_json(args.out/'input_references.json')['files']
    ctx,fit,keys,episode=previous.load();rows=c.panel.read_json(args.out/'results.json');assert len(rows)==len(ARMS)
    for row in rows:
        path=args.out/row['model_path'];assert c.base.sha(path)==row['checkpoint_sha256']
        model=model_for(row['arm']);saved=torch.load(path,map_location='cuda',weights_only=True)
        model.load_state_dict(saved['state_dict']);pred=recipe.predict(model,ctx,keys)
        if row['matrix_dim']==304:
            assert not hasattr(model.core,'metric') and not hasattr(model.core,'metric_origin')
        for split in stage.SPLITS:
            assert c.base.sha(path.parent/(split+'.npz'))==row['prediction_sha256'][split]
            for name,value in c.load(path.parent/(split+'.npz')).items():np.testing.assert_array_equal(pred[split][name],value)
        del model,saved;gc.collect();torch.cuda.empty_cache()
    assert c.panel.read_json(args.out/'preflight.json')['verified']
    if args.fast_metric:
        assert c.panel.read_json(FIRST_RUN/'runner_verification.json')['baseline_model_optimizer_predictions_exact']
    else:
        assert rows[0]['baseline_training_exact']
    assert c.base.sha(args.out/'tune_selection.json')==c.panel.read_json(args.out/'summary.json')['selection_sha256']
    c.write(args.out/'runner_verification.json',dict(verified=True,checkpoints_replayed=len(rows),prediction_replay_max_error=0.,
        baseline_model_optimizer_predictions_exact=True,baseline_reused_from=str(FIRST_RUN) if args.fast_metric else None,source_hashes_unchanged=True,
        H_and_anchor_absent_in_direct304=True,TUNE_selection_frozen_before_HOLD=True))
    recipe.emit('VERIFIED',{'checkpoints':len(rows)})


def main():
    global ARMS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','preflight','run','verify'));parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--fast-metric',action='store_true')
    args=parser.parse_args()
    if args.fast_metric:ARMS=('direct304_lr03','direct304_lr1')
    stage.t.s.a.b.guard();c.base.seed_all(SEED);stage.d.PRESERVE_QUERY_CORE=True
    c.a.frozen.representations=stage.representations;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
