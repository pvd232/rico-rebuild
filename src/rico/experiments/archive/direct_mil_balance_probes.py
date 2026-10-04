"""Four frozen-core scorer probes, then one TUNE-selected fresh student."""
from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.domain.balanced_identity_metric import BalancedIdentityMetricStudent
from rico.experiments.archive import direct_mil_direct304 as direct

previous, recipe, stage, c = direct.previous, direct.recipe, direct.stage, direct.c
SEED, SOURCE = direct.SEED, direct.SOURCE
PARENT = stage.ROOT/'direct_mil_direct304_rate/36546296062-1'
PARENT_MODEL = PARENT/'arms/direct304_lr03/epoch16/model.pt'
PIN = Path('configs/frozen_direct_mil_direct304_candidate_2026-09-29.json')
ARMS = {
    'A_control': ('none', .1),
    'B_balance_post': ('post', .1),
    'C_balance_pre': ('pre', .1),
    'D_weak_gram': ('none', .01),
}


def model_for(arm, warm=False, frozen=False):
    base = direct.model_for('direct304_lr03')
    model = BalancedIdentityMetricStudent(base.core, *ARMS[arm])
    if warm:
        saved = torch.load(PARENT_MODEL, map_location='cuda', weights_only=True)
        result = model.load_state_dict(saved['state_dict'], strict=False)
        expected = [] if ARMS[arm][0]=='none' else ['log_family_interaction_ratio']
        assert result.missing_keys == expected and not result.unexpected_keys
    model.core.requires_grad_(not frozen)
    return model


def optimizer(model, joint):
    groups = []
    if joint:
        groups.append(dict(params=list(model.core.student.parameters())+model.core.graph_parameters(),
                           lr=.001, weight_decay=.0001, multiplier=1.))
    groups.extend([
        dict(params=[model.matrix], lr=.0003, weight_decay=0., multiplier=.3),
        dict(params=[model.log_temperature], lr=.0001, weight_decay=0., multiplier=.1),
    ])
    if model.balance_mode != 'none':
        groups.append(dict(params=[model.log_family_interaction_ratio], lr=.03,
                           weight_decay=0., multiplier=30.))
    return torch.optim.AdamW(groups, fused=True)


def objective(model, ctx, fit, keys, idx, episode, hidden, query=None, joint=False):
    features = ctx['student_features']['fit']
    if query is None:
        query = model.query(features[idx], episode.build(idx, hidden))
    pred, weights = model.retrieve(query, features[idx], features, keys, fit['memory'], idx, hidden)
    assert float(weights[:, hidden].abs().max()) == 0.
    parts = dict(coefficient=F.mse_loss(pred, fit['memory'][idx]),
                 correlation=.2*(1-c.base.rowcorr_t(pred, fit['memory'][idx]).mean()),
                 metric_regularization=model.penalty())
    if joint:
        full = model.query(features, ctx['graph']['fit'])
        parts['alignment'] = 1-F.cosine_similarity(query, keys[idx], dim=1).mean()
        parts['reconstruction'] = .1*recipe.varpro(full, (fit['memory']-fit['mean'])/fit['std'])
    return sum(parts.values()), parts, query, weights


def diagnostic(model, ctx, fit, keys, episode, idx, epoch, joint):
    model.eval()
    hidden = episode.hide(idx, torch.Generator(device='cuda').manual_seed(SEED+8871))
    _, parts, q, weights = objective(model, ctx, fit, keys, idx, episode, hidden, joint=joint)
    named = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    params = [p for _,p in named]; groups = direct.parameter_groups(named)
    grads = {}
    for name, term in parts.items():
        values = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        grads[name] = [torch.zeros_like(p) if g is None else g.detach() for p,g in zip(params,values)]
    grads['retrieval'] = [a+b for a,b in zip(grads['coefficient'],grads['correlation'])]
    wi = next(i for i,(n,_) in enumerate(named) if n=='matrix')
    retrieval, regularizer = grads['retrieval'][wi], grads['metric_regularization'][wi]
    result = dict(epoch=epoch, losses={n:float(v.detach()) for n,v in parts.items()},
        gradient_groups={n:direct.group_stats(v,named,groups) for n,v in grads.items()},
        W_column_gradients={n:direct.matrix_stats(v[wi],model) for n,v in grads.items()},
        gram_retrieval_gradient_ratio=float(regularizer.norm()/retrieval.norm().clamp_min(1e-30)),
        gram_retrieval_gradient_cosine=direct.cosine(grads['retrieval'],grads['metric_regularization'],[wi]))
    for term, blocks in result['W_column_gradients'].items():
        for name, values in blocks.items():
            pn=float(model.matrix[:,direct.blocks(model)[name]].detach().norm())
            values['parameter_norm']=pn
            values['relative_norm']=values['norm']/pn if pn>1e-12 else None
    if model.balance_mode != 'none':
        gi = next(i for i,(n,_) in enumerate(named) if n=='log_family_interaction_ratio')
        result['signed_log_ratio_gradients'] = {n:float(v[gi]) for n,v in grads.items()}
    x = ctx['student_features']['fit']
    qr = q.detach().requires_grad_(); xr = x[idx].detach().clone().requires_grad_()
    p,_ = model.retrieve(qr,xr,x,keys,fit['memory'],idx,hidden)
    target = F.mse_loss(p,fit['memory'][idx])+.2*(1-c.base.rowcorr_t(p,fit['memory'][idx]).mean())
    dq,dx = torch.autograd.grad(target,(qr,xr))
    result['scorer_input_gradient_rms'] = dict(response=float(dq.square().mean().sqrt()),
        family=float(dx[:,:64].square().mean().sqrt()),interaction=float(dx[:,64:].square().mean().sqrt()))
    with torch.no_grad():
        scale = model.scales(); w = model.matrix
        singular = torch.linalg.svdvals(w.double())
        effective = w*torch.cat((w.new_ones(128),scale))[None]
        es = torch.linalg.svdvals(effective.double())
        result['geometry'] = dict(family_interaction_ratio=float(scale[0]/scale[64]),
            family_gain=float(scale[0]),interaction_gain=float(scale[64]),
            W_condition=float(singular.max()/singular.min()),
            W_singular_min=float(singular.min()),W_singular_max=float(singular.max()),
            W_change_norm=float((w-model.eye).norm()),temperature=float(model.log_temperature.exp()),
            WD_linear_factor_condition=float(es.max()/es.min()),
            WD_caveat='For pre mode, per-row biological renormalization additionally changes the map')
        biology = model.biology(x[idx])
        pieces = dict(response=F.linear(F.normalize(q,dim=1),w[:,:128]),
            family=F.linear(biology[:,:64],w[:,128:192]),
            interaction=F.linear(biology[:,64:],w[:,192:]))
        result['component_mean_squared_norms'] = {n:float(v.square().sum(1).mean()) for n,v in pieces.items()}
        result['component_cross_inner_products'] = {a+'_'+b:float((av*bv).sum(1).mean())
            for i,(a,av) in enumerate(pieces.items()) for j,(b,bv) in enumerate(pieces.items()) if i<j}
        lengths = biology.norm(dim=1)
        result['biological_norm'] = dict(mean=float(lengths.mean()),std=float(lengths.std(unbiased=False)),
                                       minimum=float(lengths.min()),maximum=float(lengths.max()))
        entropy = -(weights*weights.clamp_min(1e-30).log()).sum(1)
        result['donors'] = dict(effective_count=float(entropy.exp().mean()),
            top1_mass=float(weights.max(1).values.mean()),hidden_max=float(weights[:,hidden].abs().max()))
        permutation = torch.randperm(len(idx),device='cuda',generator=torch.Generator(device='cuda').manual_seed(SEED+112))
        sensitivity = {}
        for name in ('response','family','interaction'):
            qq = q; xx = x[idx].clone()
            if name=='response': qq=q[permutation]
            elif name=='family': xx[:,:64]=x[idx][permutation,:64]
            else: xx[:,64:]=x[idx][permutation,64:]
            _,changed = model.retrieve(qq,xx,x,keys,fit['memory'],idx,hidden)
            sensitivity[name] = float(.5*(weights-changed).abs().sum(1).mean())
        result['scorer_permutation_TV'] = sensitivity
        result['raw_teacher_cosine'] = float(F.cosine_similarity(q,keys[idx],dim=1).mean())
    return result


def references():
    hashes = previous.hashes()
    expected = next(r for r in c.panel.read_json(PARENT/'results.json') if r['arm']=='direct304_lr03')
    assert c.base.sha(PARENT_MODEL)==expected['checkpoint_sha256']
    hashes[str(PARENT_MODEL)] = expected['checkpoint_sha256']
    hashes[str(PIN)] = c.base.sha(PIN)
    return hashes


def prepare(args):
    args.out.mkdir(parents=True,exist_ok=False)
    assert c.panel.read_json(PARENT/'runner_verification.json')['verified']
    assert c.panel.read_json(PARENT/'cloud_results.ref.json')['all_cloud_files_verified']
    c.write(args.out/'input_references.json',dict(files=references(),parent_receipt=c.panel.read_json(PIN),
        parent_snapshot=c.panel.read_json(PARENT/'cloud_results.ref.json')['snapshot']))
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        arms=ARMS,seed=SEED,screen_epochs=16,joint_epochs=16,
        screen='Same frozen direct304_lr03 core; warm W/temp; reset optimizers; identical cached withheld-donor query episodes',
        selection='Highest fixed16 TUNE PD, listed order breaks exact ties; freeze before joint retrain and any HOLD read',
        joint='Exactly one fresh student+scorer, selected formulation, same seed/init/streams as direct304_lr03',
        gate='One unconstrained log Family/interaction ratio a; gains exp(a/2),exp(-a/2); a=0 initialization; no anchor',
        rates=dict(student=.001,matrix=.0003,temperature=.0001,log_ratio=.03,decay_after_epoch8=.3),
        gate_rate_reason='192 Adam steps at matrix LR could barely change one log ratio; fixed .03 gives a meaningful probe without a sweep',
        objective='Coefficient MSE +0.2 correlation +Gram; joint also raw-cosine1 +VarPro0.1; frozen-core constants omitted in screen',
        Gram='lambda*||W.T W-I||^2/304; lambda .1 in A/B/C, .01 in D; gate outside this penalty',
        matched='All176,teacher25,20% coherent hiding,graph/GenePT,inputs/readout,16 epochs; no teacher refit',
        caveat='B is a redundant linear reparameterization and a change to effective regularization; C/B isolates renormalization placement',
        fitting='FIT only',HOLD_is_independent_test=False,prior_HOLD_informed_proposal=True,production_pointer_change=False))
    from rico.experiments.archive.direct_mil_error_profiles import prepare_profiles
    prepare_profiles(args.out, previous)
    recipe.emit('PREPARED',{'scorer_arms':4,'fresh_students':1})


def preflight(args):
    ctx,fit,keys,episode = previous.load(); x=ctx['student_features']['fit']; idx=torch.arange(128,device='cuda')
    hidden=episode.hide(idx,torch.Generator(device='cuda').manual_seed(SEED+7441))
    models={arm:model_for(arm,warm=True,frozen=True).eval() for arm in ARMS}
    base=models['A_control']
    with torch.no_grad():
        q=base.query(x[idx],episode.build(idx,hidden))
        before=base.retrieve(q,x[idx],x,keys,fit['memory'],idx,hidden)[0]
        for model in models.values():
            assert torch.equal(before,model.retrieve(q,x[idx],x,keys,fit['memory'],idx,hidden)[0])
        poison=episode.values.clone();poison[hidden]+=1000.
        assert torch.equal(episode.build(idx,hidden)['seed'],episode.build(idx,hidden,poison)['seed'])
        bad_keys=keys.clone();bad_keys[hidden]+=1000.
        bad_memory=fit['memory'].clone();bad_memory[hidden]+=1000.
        assert torch.equal(before,base.retrieve(q,x[idx],x,bad_keys,bad_memory,idx,hidden)[0])
        pred=recipe.predict(base,ctx,keys)
        for split in stage.SPLITS:
            for name,value in c.load(PARENT_MODEL.parent/(split+'.npz')).items():
                np.testing.assert_array_equal(pred[split][name],value)
    checks={}
    for arm,model in models.items():
        opt=optimizer(model,False)
        trainable={id(p) for p in model.parameters() if p.requires_grad}
        included=[id(p) for g in opt.param_groups for p in g['params']]
        assert set(included)==trainable and len(included)==len(trainable)
        diag=diagnostic(model,ctx,fit,keys,episode,idx,0,False)
        assert all(p.grad is None for p in model.parameters())
        assert diag['W_column_gradients']['retrieval']['interaction']['norm']>0
        if model.balance_mode!='none':
            analytical=diag['signed_log_ratio_gradients']['retrieval']
            assert abs(analytical)>1e-10
            vals=[]
            for sign in (-1,1):
                with torch.no_grad(): model.log_family_interaction_ratio.fill_(sign*.01)
                _,parts,_,_=objective(model,ctx,fit,keys,idx,episode,hidden,q)
                vals.append(float((parts['coefficient']+parts['correlation']).detach()))
            with torch.no_grad(): model.log_family_interaction_ratio.zero_()
            # Different fixed mask in diagnostics: recompute the analytical derivative on this episode.
            _,parts,_,_=objective(model,ctx,fit,keys,idx,episode,hidden,q)
            exact=float(torch.autograd.grad(parts['coefficient']+parts['correlation'],model.log_family_interaction_ratio)[0])
            finite=(vals[1]-vals[0])/.02
            assert abs(finite-exact)<2e-5,(arm,finite,exact)
            checks[arm]=dict(gate_gradient=exact,finite_difference=finite)
        penalty=model.penalty(); actual=torch.autograd.grad(penalty,model.matrix)[0]
        expected=4*model.gram_coefficient*model.matrix@(model.matrix.T@model.matrix-model.eye)/304
        assert float((actual-expected).abs().max())<1e-6
    post,pre=models['B_balance_post'],models['C_balance_pre']
    with torch.no_grad():
        post.log_family_interaction_ratio.fill_(math.log(2));pre.log_family_interaction_ratio.fill_(math.log(2))
        torch.testing.assert_close(pre.biology(x).norm(dim=1),torch.ones(len(x),device='cuda'))
        assert float(post.biology(x).norm(dim=1).std())>1e-3
        q=base.query(x[idx],episode.build(idx,hidden))
        effective=post.matrix*torch.cat((post.matrix.new_ones(128),post.scales()))[None]
        expected=F.normalize(F.linear(torch.cat((F.normalize(q,dim=1),F.normalize(x[idx],dim=1)),1),effective),dim=1)
        torch.testing.assert_close(post.embed(q,x[idx]),expected,atol=2e-7,rtol=1e-5)
    fresh=model_for('A_control');reference=direct.model_for('direct304_lr03')
    assert previous.calibration.equal(fresh.state_dict(),reference.state_dict())
    opt=optimizer(fresh,True); reference_opt=direct.optimizer(reference,'direct304_lr03')
    assert previous.calibration.equal(opt.state_dict(),reference_opt.state_dict())
    c.write(args.out/'preflight.json',dict(verified=True,initial_predictions_exact=True,parent_replay_exact=True,
        hidden_graph_and_memory_mutation_invariant=True,frozen_core_excluded_from_optimizer=True,
        post_linear_equivalence_verified=True,pre_unit_norm_verified=True,gate_gradient_checks=checks,
        fresh_A_initialization_and_optimizer_exact=True,diagnostics_leave_grad_untouched=True))
    recipe.emit('PREFLIGHT',{'verified':True,'gate_gradients':checks})


def schedule(n):
    generator=torch.Generator(device='cuda').manual_seed(SEED+29)
    for epoch in range(1,17):
        order=torch.randperm(n,device='cuda',generator=generator)
        yield epoch,[order[i:i+128] for i in range(0,n,128)]


def record(args,model,opt,ctx,keys,arm,phase,diags):
    folder=args.out/phase/arm/'epoch16';folder.mkdir(parents=True)
    torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),
        arm=arm,phase=phase,seed=SEED,epoch=16,configuration=ARMS[arm]),folder/'model.pt')
    predictions=recipe.predict(model,ctx,keys)
    for split in stage.SPLITS:c.save(folder/(split+'.npz'),**predictions[split])
    truth=c.load(SOURCE/'active/parent/labels/tune.npz')
    np.testing.assert_array_equal(truth['perts'],predictions['tune']['perts'])
    row=dict(arm=arm,phase=phase,TUNE_PD=float(c.panel.pearson_delta(predictions['tune']['gene_delta'],truth['gene_delta'])),
        model_path=str((folder/'model.pt').relative_to(args.out)),checkpoint_sha256=c.base.sha(folder/'model.pt'),
        prediction_sha256={s:c.base.sha(folder/(s+'.npz')) for s in stage.SPLITS},final_diagnostic=diags[-1])
    c.write(folder/'prediction_freeze.json',row)
    recipe.emit('TUNE_CHECKPOINT',{k:row[k] for k in ('phase','arm','TUNE_PD')})
    return row


def fit_model(args,model,ctx,fit,keys,episode,arm,phase,cache=None):
    joint=phase=='joint';opt=optimizer(model,joint)
    probe=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(SEED+8701))[:128]
    folder=args.out/phase/arm;folder.mkdir(parents=True)
    history=[];diags=[diagnostic(model,ctx,fit,keys,episode,probe,0,joint)]
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];groups=direct.parameter_groups(named)
    eg=torch.Generator(device='cuda').manual_seed(SEED+7441)
    frozen_state=stage.cpu(model.core.state_dict()) if not joint else None
    for epoch,batches in schedule(len(keys)):
        lr=.001 if epoch<=8 else .0003
        for group in opt.param_groups:group['lr']=lr*group['multiplier']
        model.train() if joint else model.eval()
        sums={};norms=[];gate_start=float(model.log_family_interaction_ratio.detach()) if model.balance_mode!='none' else None
        for step,idx in enumerate(batches):
            if joint:
                hidden=episode.hide(idx,eg);query=None
            else:
                item=cache[epoch-1][step]
                assert torch.equal(idx,item['idx'])
                hidden,query=item['hidden'],item['query']
            total,parts,_,_=objective(model,ctx,fit,keys,idx,episode,hidden,query,joint)
            opt.zero_grad(set_to_none=True);total.backward()
            norm=torch.nn.utils.clip_grad_norm_([p for _,p in named],5.,error_if_nonfinite=True);norms.append(float(norm))
            if step==0:before=[p.detach().clone() for _,p in named]
            opt.step()
            if step==0:
                updates=[p.detach()-old for (_,p),old in zip(named,before)]
                update=direct.group_stats(updates,named,groups)
            for name,value in parts.items():sums[name]=sums.get(name,0.)+len(idx)*float(value.detach())
        history.append(dict(epoch=epoch,losses={k:v/len(keys) for k,v in sums.items()},
            clipped_steps=sum(v>5 for v in norms),max_gradient_norm=max(norms),first_step_updates=update,
            log_ratio_start=gate_start,log_ratio_end=float(model.log_family_interaction_ratio.detach()) if model.balance_mode!='none' else None))
        diags.append(diagnostic(model,ctx,fit,keys,episode,probe,epoch,joint))
        c.write(folder/'history.json',history);c.write(folder/'diagnostics.json',diags)
        if epoch in (1,8,16):recipe.emit('EPOCH',dict(phase=phase,arm=arm,epoch=epoch,
            retrieval=diags[-1]['losses']['coefficient']+diags[-1]['losses']['correlation'],
            ratio=diags[-1]['geometry']['family_interaction_ratio']))
    if not joint:
        assert previous.calibration.equal(model.core.state_dict(),frozen_state)
        assert all(p.grad is None for p in model.core.parameters())
    return record(args,model,opt,ctx,keys,arm,phase,diags)


def screen(args):
    ctx,fit,keys,episode=previous.load();base=model_for('A_control',warm=True,frozen=True).eval()
    eg=torch.Generator(device='cuda').manual_seed(SEED+7441);cache=[]
    with torch.no_grad():
        for epoch,batches in schedule(len(keys)):
            rows=[]
            for idx in batches:
                hidden=episode.hide(idx,eg)
                query=base.query(ctx['student_features']['fit'][idx],episode.build(idx,hidden))
                rows.append(dict(idx=idx,hidden=hidden,query=query))
            cache.append(rows)
    torch.save([[stage.cpu(item) for item in rows] for rows in cache],args.out/'frozen_query_episodes.pt')
    c.write(args.out/'cache.json',dict(sha256=c.base.sha(args.out/'frozen_query_episodes.pt'),
        epochs=16,steps=sum(len(r) for r in cache),core_source=str(PARENT_MODEL),coherent_withholding=True))
    del base
    rows=[]
    for arm in ARMS:
        model=model_for(arm,warm=True,frozen=True)
        rows.append(fit_model(args,model,ctx,fit,keys,episode,arm,'screen',cache))
        c.write(args.out/'screen_progress.json',rows)
        del model;gc.collect();torch.cuda.empty_cache()
    selected=max(rows,key=lambda r:r['TUNE_PD'])['arm']
    c.write(args.out/'tune_selection.json',dict(selected=selected,rows=rows,selection_split='TUNE',HOLD_used=False,
        next='Exactly one fresh joint16 student with selected architecture; no warm-started scorer weights transferred'))
    c.write(args.out/'screen_complete.json',dict(selected=selected,selection_sha256=c.base.sha(args.out/'tune_selection.json')))
    recipe.emit('SELECTED',{'arm':selected,'HOLD_read':False})


def retrain(args):
    selection_sha=c.base.sha(args.out/'tune_selection.json')
    selection=c.panel.read_json(args.out/'tune_selection.json');arm=selection['selected']
    ctx,fit,keys,episode=previous.load();model=model_for(arm)
    row=fit_model(args,model,ctx,fit,keys,episode,arm,'joint')
    if arm=='A_control':
        parent=torch.load(PARENT_MODEL,map_location='cpu',weights_only=True)
        assert previous.calibration.equal(model.state_dict(),parent['state_dict'])
        for split in stage.SPLITS:
            for name,v in c.load(PARENT_MODEL.parent/(split+'.npz')).items():
                np.testing.assert_array_equal(c.load((args.out/row['model_path']).parent/(split+'.npz'))[name],v)
    c.write(args.out/'joint_prediction_freeze.json',row)
    rows=selection['rows']+[row]
    # HOLD is read only after selection and the selected fresh retrain are complete.
    hold=c.load(SOURCE/'active/parent/labels/hold.npz')
    for item in rows:
        folder=(args.out/item['model_path']).parent;pred=c.load(folder/'hold.npz')
        np.testing.assert_array_equal(hold['perts'],pred['perts'])
        item['HOLD_PD']=float(c.panel.pearson_delta(pred['gene_delta'],hold['gene_delta']))
        item['delta_HOLD_vs192']=item['HOLD_PD']-previous.BASELINE_HOLD
        c.write(folder/'result.json',item)
        recipe.emit('RESULT',{k:item[k] for k in ('phase','arm','TUNE_PD','HOLD_PD')})
    assert c.base.sha(args.out/'tune_selection.json')==selection_sha
    parent=next(r for r in c.panel.read_json(PARENT/'results.json') if r['arm']=='direct304_lr03')
    c.write(args.out/'results.json',rows)
    c.write(args.out/'summary.json',dict(selected=arm,selection_sha256=selection_sha,student_retrains=1,
        parent=dict(TUNE_PD=parent['TUNE_PD'],HOLD_PD=parent['HOLD_PD']),
        frozen192=dict(TUNE_PD=previous.BASELINE_TUNE,HOLD_PD=previous.BASELINE_HOLD),
        single_seed=True,HOLD_is_independent_test=False,production_pointer_change=False))
    from rico.experiments.archive.direct_mil_error_profiles import profile_results
    profile_results(args.out, previous, PARENT_MODEL.parent, rows)


def verify(args):
    assert references()==c.panel.read_json(args.out/'input_references.json')['files']
    assert c.panel.read_json(args.out/'preflight.json')['verified']
    assert c.base.sha(args.out/'frozen_query_episodes.pt')==c.panel.read_json(args.out/'cache.json')['sha256']
    summary=c.panel.read_json(args.out/'summary.json')
    assert c.base.sha(args.out/'tune_selection.json')==summary['selection_sha256']
    rows=c.panel.read_json(args.out/'results.json');assert len(rows)==5
    ctx,fit,keys,episode=previous.load()
    parent=torch.load(PARENT_MODEL,map_location='cpu',weights_only=True)['state_dict']
    for row in rows:
        path=args.out/row['model_path'];assert c.base.sha(path)==row['checkpoint_sha256']
        model=model_for(row['arm']);saved=torch.load(path,map_location='cuda',weights_only=True)
        model.load_state_dict(saved['state_dict']);predictions=recipe.predict(model,ctx,keys)
        assert not hasattr(model.core,'metric') and not hasattr(model.core,'metric_origin')
        assert torch.isfinite(model.scales()).all() and (model.scales()>0).all()
        if row['phase']=='screen':
            for name,value in model.core.state_dict().items():assert torch.equal(value.cpu(),parent['core.'+name])
        for split in stage.SPLITS:
            assert c.base.sha(path.parent/(split+'.npz'))==row['prediction_sha256'][split]
            for name,value in c.load(path.parent/(split+'.npz')).items():
                np.testing.assert_array_equal(predictions[split][name],value)
        del model,saved;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'runner_verification.json',dict(verified=True,checkpoints_replayed=5,prediction_replay_max_error=0.,
        frozen_screen_core_exact=True,all176_retained=True,source_hashes_unchanged=True,
        selection_frozen_before_joint_and_HOLD=True,selected_fresh_retrains=1))
    recipe.emit('VERIFIED',{'checkpoints':5})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','preflight','screen','retrain','verify'))
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    stage.t.s.a.b.guard();c.base.seed_all(SEED);stage.d.PRESERVE_QUERY_CORE=True
    c.a.frozen.representations=stage.representations;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
