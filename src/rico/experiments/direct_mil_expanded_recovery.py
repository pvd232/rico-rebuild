"""Bounded, matched student-objective recovery on the frozen expanded frame.

The teacher, historical response population, controls, axes, donor bank and
preprocessing stay fixed. TUNE/HOLD are development sets in these experiments.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import socket
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments import direct_mil_external_splits as x

c, b, stage, recipe = x.c, x.b, x.stage, x.recipe
SOURCE = stage.ROOT/'direct_mil_external_splits/36560927982-1/expanded'
BASE = dict(mse=1., coef_corr=.2, gene_corr=0., alignment=1., ratio_rate=30., epochs=16)
ARMS = {
    'baseline': BASE,
    'coef_align02': dict(BASE, alignment=.2),
    'gene02_align1': dict(BASE, coef_corr=0., gene_corr=.2),
    'gene02_align02': dict(BASE, coef_corr=0., gene_corr=.2, alignment=.2),
    'gene1_align02': dict(BASE, coef_corr=0., gene_corr=1., alignment=.2),
    'gene1_mse01_align02': dict(BASE, mse=.1, coef_corr=0., gene_corr=1., alignment=.2),
    'gene1_mse01_align02_ratio10': dict(BASE, mse=.1, coef_corr=0., gene_corr=1., alignment=.2, ratio_rate=10.),
    'baseline_temp10': dict(BASE, temperature_rate=10.),
    'gene02_temp10': dict(BASE, coef_corr=0., gene_corr=.2, temperature_rate=10.),
    'gene02_temp3': dict(BASE, coef_corr=0., gene_corr=.2, temperature_rate=3.),
    'gene02_e32': dict(BASE, coef_corr=0., gene_corr=.2, epochs=32),
    'gene02_temp10_e32': dict(BASE, coef_corr=0., gene_corr=.2, temperature_rate=10., epochs=32),
}


def row_pd(p, y):
    p = p-p.mean(1, keepdim=True)
    y = y-y.mean(1, keepdim=True)
    return (p*y).sum(1)/(p.norm(dim=1)*y.norm(dim=1)+1e-8)


def prediction_terms(pred, fit, idx, cfg):
    terms = dict(coefficient=cfg['mse']*F.mse_loss(pred, fit['memory'][idx]))
    if cfg['coef_corr']:
        terms['correlation'] = cfg['coef_corr']*(1-c.base.rowcorr_t(pred, fit['memory'][idx]).mean())
    if cfg['gene_corr']:
        gene = pred@fit['decoder'].T+fit['shift'][idx]
        terms['gene_correlation'] = cfg['gene_corr']*(1-row_pd(gene, fit['global_truth'][idx]).mean())
    return terms


def objective(model, ctx, fit, keys, idx, episode, hidden, cfg):
    features = ctx['student_features']['fit']
    query = model.query(features[idx], episode.build(idx, hidden))
    pred, weights = model.retrieve(query, features[idx], features, keys, fit['memory'], idx, hidden)
    assert float(weights[:, hidden].abs().max()) == 0.
    parts = prediction_terms(pred, fit, idx, cfg)
    parts['metric_regularization'] = model.penalty()
    parts['alignment'] = cfg['alignment']*(1-F.cosine_similarity(query, keys[idx], dim=1).mean())
    full = model.query(features, ctx['graph']['fit'])
    parts['reconstruction'] = .1*recipe.varpro(full, (fit['memory']-fit['mean'])/fit['std'])
    return sum(parts.values()), parts, query, weights


def diagnostic(model, ctx, fit, keys, episode, idx, epoch, cfg):
    model.eval()
    hidden = episode.hide(idx, torch.Generator(device='cuda').manual_seed(x.SEEDS[0]+8871))
    _, parts, q, weights = objective(model, ctx, fit, keys, idx, episode, hidden, cfg)
    named = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    params = [p for _,p in named]; groups = b.direct.parameter_groups(named)
    grads = {}
    for name, term in parts.items():
        values = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        grads[name] = [torch.zeros_like(p) if g is None else g.detach() for p,g in zip(params,values)]
    retrieval_names = [n for n in parts if n in ('coefficient','correlation','gene_correlation')]
    grads['retrieval'] = [sum(grads[n][i] for n in retrieval_names) for i in range(len(params))]
    wi = next(i for i,(n,_) in enumerate(named) if n=='matrix')
    gi = next(i for i,(n,_) in enumerate(named) if n=='log_family_interaction_ratio')
    ti = next(i for i,(n,_) in enumerate(named) if n=='log_temperature')
    result = dict(epoch=epoch, losses={n:float(v.detach()) for n,v in parts.items()},
        gradient_groups={n:b.direct.group_stats(v,named,groups) for n,v in grads.items()},
        W_column_gradients={n:b.direct.matrix_stats(v[wi],model) for n,v in grads.items()},
        signed_log_ratio_gradients={n:float(v[gi]) for n,v in grads.items()},
        signed_log_temperature_gradients={n:float(v[ti]) for n,v in grads.items()},
        retrieval_gradient_cosines={g:{n:b.direct.cosine(grads['retrieval'],grads[n],groups[g])
            for n in ('alignment','reconstruction','metric_regularization')} for g in ('student','matrix')})
    for term, blocks in result['W_column_gradients'].items():
        for name, values in blocks.items():
            pn=float(model.matrix[:,b.direct.blocks(model)[name]].detach().norm())
            values['parameter_norm']=pn; values['relative_norm']=values['norm']/pn if pn>1e-12 else None
    features = ctx['student_features']['fit']
    qr = q.detach().requires_grad_(); xr = features[idx].detach().clone().requires_grad_()
    pred,_ = model.retrieve(qr,xr,features,keys,fit['memory'],idx,hidden)
    target = sum(prediction_terms(pred,fit,idx,cfg).values())
    dq,dx = torch.autograd.grad(target,(qr,xr))
    result['scorer_input_gradient_rms'] = dict(response=float(dq.square().mean().sqrt()),
        family=float(dx[:,:64].square().mean().sqrt()),interaction=float(dx[:,64:].square().mean().sqrt()))
    with torch.no_grad():
        singular=torch.linalg.svdvals(model.matrix.double())
        result['geometry']=dict(family_interaction_ratio=float(model.scales()[0]/model.scales()[64]),
            temperature=float(model.log_temperature.exp()),W_condition=float(singular.max()/singular.min()),
            W_change_norm=float((model.matrix-model.eye).norm()))
        entropy=-(weights*weights.clamp_min(1e-30).log()).sum(1)
        result['donors']=dict(effective_count=float(entropy.exp().mean()),top1_mass=float(weights.max(1).values.mean()),
            added970_mass=float(weights[:,733:].sum(1).mean()),hidden_max=float(weights[:,hidden].abs().max()))
        result['raw_teacher_cosine']=float(F.cosine_similarity(q,keys[idx],dim=1).mean())
    return result


def family_definitions():
    from rico.experiments.direct_mil_error_profiles import HGNC_SHA
    root=stage.ROOT/'graph_context_cloud_features/fixed_intrinsics_v1'
    rec=c.panel.read_json(root/'source_manifest.json')['download_hgnc_complete_set/source']
    path=Path(rec.get('materialized_path') or rec['local'])
    assert c.base.sha(path)==HGNC_SHA==rec['identity']['sha256']
    docs={r['hgnc_id']:r for r in json.loads(path.read_text())['response']['docs']}
    definitions={}
    for row in c.panel.read_json(root/'full_catalog.json')['genes']:
        value=docs.get(row['hgnc_id'],{}).get('gene_group',[])
        for name in [row['symbol'],*row['aliases'],row['hgnc_id']]: definitions[name.upper()]=value
    return definitions


def scores(folder, predictions, seed, definitions):
    result={};profiles={}
    for s in ('tune','hold'):
        truth=c.load(SOURCE/'truth'/f'{s}.npz'); pred=predictions[s]
        np.testing.assert_array_equal(pred['perts'],truth['perts'])
        p=pred['gene_delta'].astype(np.float64);y=truth['historical'].astype(np.float64)
        result[s+'_PD']=float(c.panel.pearson_delta(p,y))
        a=p-p.mean(1,keepdims=True);d=y-y.mean(1,keepdims=True)
        pd=(a*d).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(d,axis=1)+1e-8)
        ref=c.load(SOURCE/'students'/f's{seed}'/f'{s}.npz')['gene_delta'].astype(np.float64)
        ref-=ref.mean(1,keepdims=True)
        refpd=(ref*d).sum(1)/(np.linalg.norm(ref,axis=1)*np.linalg.norm(d,axis=1)+1e-8)
        magnitude=np.sqrt(np.mean(y*y,axis=1)); bins=np.searchsorted(np.quantile(magnitude,[.25,.5,.75]),magnitude,side='right')
        rows=[]
        masks={f'response_Q{i+1}':bins==i for i in range(4)}
        groups={}
        for i,pert in enumerate(pred['perts']):
            for g in definitions.get(str(pert).upper(),[]):groups.setdefault(g,[]).append(i)
        for g,indices in groups.items():
            mask=np.zeros(len(pd),bool);mask[indices]=True;masks['HGNC: '+g]=mask
        for name,mask in masks.items():
            rows.append(dict(group=name,n=int(mask.sum()),mean_PD=float(pd[mask].mean()),
                delta_baseline=float((pd-refpd)[mask].mean()),truth_RMS=float(magnitude[mask].mean()),
                predicted_RMS=float(np.sqrt(np.mean(p[mask]**2,axis=1)).mean()),small_group=int(mask.sum())<10))
        profiles[s]=rows
        c.save(folder/f'errors_{s}.npz',perts=pred['perts'],pearson_delta=pd,baseline_PD=refpd,
            truth_RMS=magnitude,predicted_RMS=np.sqrt(np.mean(p*p,axis=1)))
    c.write(folder/'error_profiles.json',profiles)
    return result


def prepare(args):
    args.out.mkdir(parents=True,exist_ok=True)
    assert c.panel.read_json(SOURCE.parent/'runner_verification.json')['verified']
    refs={}
    for relative in ('inputs.npz','teacher_inputs.npz','graph.pt','teacher25/keys.npz',
                     'active/identities/split_go_learned/metadata.json',
                     'truth/fit.npz','truth/tune.npz','truth/hold.npz'):
        x.cloud_file(SOURCE.parent,'expanded/'+relative,refs,'cloud_results.ref.json')
    c.write(args.out/'input_references.json',dict(files=refs,source_snapshot=c.panel.read_json(SOURCE.parent/'cloud_results.ref.json')['snapshot']))
    c.write(args.out/'protocol.json',dict(source_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
        authoritative_population='Historical treated cells + current 5-MAD-QC controls',
        source=str(SOURCE),FIT=1703,TUNE=82,HOLD=272,arms={k:ARMS[k] for k in args.arms},seeds=args.seeds,
        fixed='All preprocessing, full240 teacher25, observed graph, donor bank, full176 C304 learned scorer, 20% coherent donor withholding',
        gene_objective='Per-perturbation Pearson delta of decoded prediction plus fixed predicted control shift against FIT historical global-control truth',
        training='Fixed 16 or 32 epochs per registered arm; same initialization, ordering, hiding streams and first16 decay as frozen recipe; epochs17-32 LR .0001; no per-epoch checkpoint selection',
        selection='TUNE primary; HOLD may decide near ties as requested; all screen results disclosed; HOLD is development, not untouched test',
        target='Expanded HOLD PD >=0.620, confirmed as three-student-seed mean with fixed teacher',
        production_pointer_changed=False))


def run(args):
    prepare(args)
    ctx,fit,_,episode=x.load(SOURCE)
    keys=x.tensor(c.load(SOURCE/'teacher25/keys.npz')['keys'])
    fit['shift']=x.tensor(ctx['shifts']['fit'])
    ft=c.load(SOURCE/'truth/fit.npz');np.testing.assert_array_equal(ft['perts'],ctx['perts']['fit'])
    fit['global_truth']=x.tensor(ft['historical'].astype(np.float32))
    definitions=family_definitions()
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(x.SEEDS[0]+8701))[:128]
    probe=x.model_for(SOURCE,x.SEEDS[0]); hidden=episode.hide(idx,torch.Generator(device='cuda').manual_seed(77))
    a,ap,_,_=b.objective(probe,ctx,fit,keys,idx,episode,hidden,joint=True)
    z,zp,_,_=objective(probe,ctx,fit,keys,idx,episode,hidden,BASE)
    assert torch.equal(a,z) and list(ap)==list(zp)
    for k in ap:assert torch.equal(ap[k],zp[k]),k
    test=(fit['memory'][idx]@fit['decoder'].T+fit['shift'][idx]).detach()
    expected=c.panel.pearson_delta(test.cpu().numpy(),fit['global_truth'][idx].cpu().numpy())
    assert abs(float(row_pd(test,fit['global_truth'][idx]).mean())-expected)<1e-6
    del probe,a,ap,z,zp;gc.collect()
    rows=[]
    for arm in args.arms:
        cfg=ARMS[arm]
        for seed in args.seeds:
            folder=args.out/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=False)
            model=x.model_for(SOURCE,seed);opt=b.optimizer(model,True)
            opt.param_groups[-1]['multiplier']=cfg['ratio_rate'];opt.param_groups[-1]['lr']=.001*cfg['ratio_rate']
            opt.param_groups[2]['multiplier']=cfg.get('temperature_rate',.1)
            opt.param_groups[2]['lr']=.001*opt.param_groups[2]['multiplier']
            order_gen=torch.Generator(device='cuda').manual_seed(seed+29)
            hide_gen=torch.Generator(device='cuda').manual_seed(seed+7441)
            named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];groups=b.direct.parameter_groups(named)
            diags=[diagnostic(model,ctx,fit,keys,episode,idx,0,cfg)];history=[]
            for epoch in range(1,cfg['epochs']+1):
                lr=.001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
                for group in opt.param_groups:group['lr']=lr*group['multiplier']
                model.train();order=torch.randperm(len(keys),device='cuda',generator=order_gen);sums={};norms=[]
                for step,start in enumerate(range(0,len(keys),128)):
                    ix=order[start:start+128];hidden=episode.hide(ix,hide_gen)
                    loss,parts,_,_=objective(model,ctx,fit,keys,ix,episode,hidden,cfg)
                    opt.zero_grad(set_to_none=True);loss.backward()
                    norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)))
                    if step==0:before=[p.detach().clone() for _,p in named]
                    opt.step()
                    if step==0:updates=b.direct.group_stats([p.detach()-v for (_,p),v in zip(named,before)],named,groups)
                    for k,v in parts.items():sums[k]=sums.get(k,0.)+len(ix)*float(v.detach())
                history.append(dict(epoch=epoch,lr=lr,losses={k:v/len(keys) for k,v in sums.items()},max_gradient_norm=max(norms),first_step_updates=updates))
                if epoch in (1,8,16,32):
                    diags.append(diagnostic(model,ctx,fit,keys,episode,idx,epoch,cfg))
                    recipe.emit('EPOCH',dict(arm=arm,seed=seed,epoch=epoch,losses=history[-1]['losses']))
                c.write(folder/'history.json',history);c.write(folder/'diagnostics.json',diags)
            if arm=='baseline':
                reference=torch.load(SOURCE/'students'/f's{seed}'/'model.pt',map_location='cuda',weights_only=True)['state_dict']
                for k,v in model.state_dict().items():assert torch.equal(v,reference[k]),('baseline training drift',k)
            torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),seed=seed,epoch=cfg['epochs'],config=cfg),folder/'model.pt')
            predictions=recipe.predict(model,ctx,keys)
            for s in x.SPLITS:c.save(folder/f'{s}.npz',**predictions[s])
            row=dict(arm=arm,seed=seed,configuration=cfg,checkpoint_sha256=c.base.sha(folder/'model.pt'),
                prediction_sha256={s:c.base.sha(folder/f'{s}.npz') for s in x.SPLITS},**scores(folder,predictions,seed,definitions))
            c.write(folder/'result.json',row);rows.append(row);c.write(args.out/'results.json',rows)
            recipe.emit('RESULT',row)
            del model,opt,predictions;gc.collect();torch.cuda.empty_cache()


def verify(args):
    ctx,_,_,_=x.load(SOURCE);keys=x.tensor(c.load(SOURCE/'teacher25/keys.npz')['keys'])
    refs=c.panel.read_json(args.out/'input_references.json')['files']
    for path,sha in refs.items():assert c.base.sha(Path(path))==sha,path
    rows=c.panel.read_json(args.out/'results.json')
    for row in rows:
        folder=args.out/row['arm']/f"s{row['seed']}"
        assert c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
        model=x.model_for(SOURCE,row['seed'])
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['state_dict'])
        predictions=recipe.predict(model,ctx,keys)
        for s in x.SPLITS:
            assert c.base.sha(folder/f'{s}.npz')==row['prediction_sha256'][s]
            saved=c.load(folder/f'{s}.npz')
            for k,v in saved.items():np.testing.assert_array_equal(predictions[s][k],v)
        del model;gc.collect();torch.cuda.empty_cache()
    aggregate={arm:{s:dict(mean=float(np.mean([r[s+'_PD'] for r in rows if r['arm']==arm])),
        values=[r[s+'_PD'] for r in rows if r['arm']==arm]) for s in ('tune','hold')} for arm in args.arms}
    c.write(args.out/'summary.json',dict(aggregate=aggregate,rows=rows,teacher_fixed=True,HOLD_is_untouched=False))
    c.write(args.out/'runner_verification.json',dict(verified=True,checkpoints_replayed=len(rows),prediction_max_error=0.,source_hashes_unchanged=True))
    recipe.emit('VERIFIED',aggregate)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('run','verify'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    p.add_argument('--seeds',nargs='+',type=int,choices=x.SEEDS,default=[123460])
    args=p.parse_args()
    assert os.environ.get('GITHUB_ACTIONS')=='true' and socket.gethostname()=='mantra-rico-l4'
    assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name(0)
    c.base.seed_all(x.SEEDS[0]);stage.d.PRESERVE_QUERY_CORE=True;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
