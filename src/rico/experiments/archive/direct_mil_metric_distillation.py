"""Four matched students: shared-metric geometry versus alignment strength."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.domain.archive.metric_distillation import metric_alignment
from rico.experiments.archive import direct_mil_training_calibration as calibration

recipe, stage, c = calibration.recipe, calibration.stage, calibration.c
SOURCE = calibration.SOURCE
CALIBRATED = stage.ROOT/'direct_mil_training_calibration/36541345625-1'
PIN = Path('configs/frozen_direct_mil_merged_calibrated_baseline_2026-09-29.json')
SEED = 123460
ARMS = (('raw1', 'raw', 1.), ('metric2', 'metric', 2.),
        ('metric1', 'metric', 1.), ('raw0p5', 'raw', .5))
BASELINE_TUNE, BASELINE_HOLD = .36663203299193164, .5907602484196287


def hashes():
    pin = c.panel.read_json(PIN)
    result = {}
    for rel, row in pin['upstream_files'].items():
        assert c.base.sha(SOURCE/rel) == row['sha256'], rel
        result[str(SOURCE/rel)] = row['sha256']
    prefix = 'experiments/direct_mil_press_graph/36541345625/'
    for row in pin['artifacts'].values():
        assert row['path'].startswith(prefix)
        path = CALIBRATED/row['path'].removeprefix(prefix)
        assert c.base.sha(path) == row['sha256'], str(path)
        result[str(path)] = row['sha256']
    # Also cover every inherited dependency the experiment loader opens.
    for rel, digest in calibration.source_hashes().items():
        result[str(SOURCE/rel)] = digest
    return result


def load():
    ctx, fit, _ = recipe.load(SOURCE)
    keys = torch.as_tensor(c.load(CALIBRATED/'teacher25/keys.npz')['keys'], device='cuda')
    assert not keys.requires_grad
    return ctx, fit, keys, recipe.EpisodeGraph(SOURCE, ctx)


def loss(model, ctx, fit, keys, idx, episode, hidden, space, weight):
    if space == 'raw' and weight == 1.:
        return recipe.student_loss(model, ctx, fit, keys, idx, episode, hidden)
    features = ctx['student_features']['fit']
    query = model.query(features[idx], episode.build(idx, hidden))
    pred, weights = model.retrieve(query, features[idx], features, keys, fit['memory'], idx, hidden)
    assert float(weights[:, hidden].abs().max()) == 0.
    full = model.query(features, ctx['graph']['fit'])
    alignment = (metric_alignment(model, query, keys[idx], features[idx], detach_metric=space=='metric_stop') if space.startswith('metric')
                 else 1-F.cosine_similarity(query, keys[idx], dim=1).mean())
    parts = dict(coefficient=F.mse_loss(pred, fit['memory'][idx]),
        correlation=.2*(1-c.base.rowcorr_t(pred, fit['memory'][idx]).mean()),
        alignment=weight*alignment, metric_regularization=model.penalty(),
        biology_regularization=model.core.anchor_loss(),
        reconstruction=.1*recipe.varpro(full, (fit['memory']-fit['mean'])/fit['std']))
    return sum(parts.values()), parts


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=False)
    assert c.panel.read_json(CALIBRATED/'runner_verification.json')['verified']
    c.write(args.out/'input_references.json', dict(files=hashes(),
        baseline_receipt=c.panel.read_json(PIN), baseline_receipt_sha256=c.base.sha(PIN),
        teacher_keys=str(CALIBRATED/'teacher25/keys.npz'), upstream=str(SOURCE)))
    followup = args.route_retrieval_only
    c.write(args.out/'protocol.json', dict(source_commit=os.environ['GITHUB_SHA'],
        github_run_id=os.environ['GITHUB_RUN_ID'], arms=ARMS, student_seed=SEED,
        teacher_seed=SEED, teacher_epochs=25, student_epochs=16,
        teacher='Reused hash-pinned frozen teacher25 keys; no teacher update',
        primary=('metric_stop2 and metric_stop1 versus raw1' if followup else 'metric2 versus raw1; raw0p5 controls initial loss scale of metric1'),
        metric=('Exact same embed values; W/H detached for alignment only, remain trained by retrieval and existing anchors' if followup else 'Exact TransferStudent.embed on both sides; frozen teacher response; live shared W and H gradients on both sides'),
        fixed='H0.3x,W0.03x,T0.1x,Gram/H anchors,20% coherent withholding,VarPro,graph/GenePT,all inputs and readout gain1',
        selection='Maximum TUNE PD over listed fixed16 checkpoints; exact ties favor listed arm order',
        diagnostic='Raw and metric alignment, response/biology W energy, Gram deviation and retrieval sensitivity to response permutation',
        fitting='FIT only', HOLD_is_independent_test=False, production_pointer_change=False,
        no_teacher_retraining=True, no_architecture_sweep=True,
        adaptive_followup_to=('36543551064' if followup else None),
        prior_HOLD_results_informed_followup=followup))
    recipe.emit('PREPARED', {'arms':len(ARMS), 'teacher_reused':True})


def preflight(args):
    ctx, fit, keys, episode = load()
    model = recipe.TransferStudent(SOURCE, SEED, True)
    idx = torch.arange(128, device='cuda'); features = ctx['student_features']['fit'][idx]
    q = model.query(features, {k:v[idx] for k,v in ctx['graph']['fit'].items()}).detach().requires_grad_()
    target = keys[idx].detach().clone().requires_grad_()
    raw = 1-F.cosine_similarity(q, target.detach(), dim=1).mean()
    aligned = 2*metric_alignment(model, q, target, features)
    scale_error = float((aligned-raw).abs().detach())
    ga = torch.autograd.grad(raw, q, retain_graph=True)[0]
    gb = torch.autograd.grad(aligned, q, retain_graph=True)[0]
    gradient_error = float((ga-gb).abs().max())
    assert scale_error < 1e-6 and gradient_error < 1e-6
    # The response target is fixed, but W and H are live on both paths.
    wg, hg, kg = torch.autograd.grad(aligned, (model.matrix, model.core.metric.weight, target), allow_unused=True)
    assert wg is not None and float(wg.norm()) > 0 and kg is None
    assert hg is not None
    with torch.no_grad():
        model.matrix[0,128] = .02
        model.matrix[128,0] = -.01
    changed = metric_alignment(model,q,target,features)
    wgrad, hgrad = torch.autograd.grad(changed,(model.matrix,model.core.metric.weight))
    assert float(wgrad.norm()) > 0 and float(hgrad.norm()) > 0
    stopped = metric_alignment(model,q,target,features,detach_metric=True)
    assert torch.equal(stopped,changed)
    sq, sw, sh = torch.autograd.grad(stopped,(q,model.matrix,model.core.metric.weight),allow_unused=True)
    assert float(sq.norm())>0 and sw is None and sh is None
    assert abs(float(metric_alignment(model,q,q,features).detach())) < 1e-6
    hidden = episode.hide(idx,torch.Generator(device='cuda').manual_seed(SEED+7441))
    poisoned = episode.values.clone(); poisoned[hidden] += 1000.
    assert torch.equal(episode.build(idx,hidden)['seed'],episode.build(idx,hidden,poisoned)['seed'])
    # Evaluate the full new objective, including masked retrieval, with finite gradients.
    space = 'metric_stop' if args.route_retrieval_only else 'metric'
    total, _ = loss(model,ctx,fit,keys,idx,episode,hidden,space,2.)
    total.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert float(model.matrix.grad.norm())>0 and float(model.core.metric.weight.grad.norm())>0
    c.write(args.out/'preflight.json',dict(verified=True, initial_weight2_loss_error=scale_error,
        initial_response_gradient_error=gradient_error, teacher_target_detached=True,
        shared_W_gradient_norm=float(wgrad.norm()), shared_H_gradient_norm=float(hgrad.norm()),
        hidden_donor_mutation_invariant=True, finite_full_loss_gradients=True,
        detached_metric_forward_exact=True, detached_metric_response_gradient_live=True,
        detached_metric_alignment_only_W_H_gradients_absent=True))
    recipe.emit('PREFLIGHT',c.panel.read_json(args.out/'preflight.json'))


@torch.no_grad()
def diagnostics(model, ctx, keys, predictions):
    features = ctx['student_features']['fit']
    q = torch.as_tensor(predictions['fit']['student_query'],device='cuda')
    singular = torch.linalg.svdvals(model.matrix)
    # A FIT-only fixed permutation checks whether retrieval still uses response.
    perm = torch.randperm(len(q),device='cuda',generator=torch.Generator(device='cuda').manual_seed(SEED+101))
    idx = torch.arange(len(q),device='cuda')
    _, ordinary = model.retrieve(q,features,features,keys,ctx['memory'],idx)
    _, shuffled = model.retrieve(q[perm],features,features,keys,ctx['memory'],idx)
    return dict(FIT_raw_alignment=float(F.cosine_similarity(q,keys,dim=1).mean()),
        FIT_metric_alignment=float(1-metric_alignment(model,q,keys,features)),
        W_response_energy=float(model.matrix[:,:128].square().sum()/128),
        W_biology_energy=float(model.matrix[:,128:].square().sum()/64),
        W_singular_min=float(singular.min()), W_singular_max=float(singular.max()),
        W_gram_penalty=float(model.penalty()),
        W_change_norm=float((model.matrix-model.eye).norm()),
        H_interaction_norm=float(model.core.metric.weight[:,64:].norm()),
        temperature=float(model.log_temperature.exp()),
        FIT_response_permutation_retrieval_TV=float(.5*(ordinary-shuffled).abs().sum(1).mean()))


def record(args, model, opt, ctx, keys, arm, space, weight):
    folder = args.out/'arms'/arm/'epoch16'; folder.mkdir(parents=True)
    torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),
        seed=SEED, epoch=16, alignment_space=space, alignment_weight=weight),folder/'model.pt')
    predictions = recipe.predict(model,ctx,keys)
    for split in stage.SPLITS: c.save(folder/(split+'.npz'),**predictions[split])
    control = arm == 'raw1'
    if control:
        old = CALIBRATED/'arms/teacher25_H0p3/epoch16'
        checkpoint = torch.load(old/'model.pt',map_location='cpu',weights_only=True)
        assert calibration.equal(model.state_dict(),checkpoint['state_dict']), 'Baseline model drift'
        assert calibration.equal(opt.state_dict(),checkpoint['optimizer']), 'Baseline optimizer drift'
        for split in stage.SPLITS:
            for key, value in c.load(old/(split+'.npz')).items():
                np.testing.assert_array_equal(predictions[split][key], value)
    tune = c.load(SOURCE/'active/parent/labels/tune.npz')
    np.testing.assert_array_equal(tune['perts'],predictions['tune']['perts'])
    row = dict(arm=arm, alignment_space=space, alignment_weight=weight, student_epochs=16,
        TUNE_PD=float(c.panel.pearson_delta(predictions['tune']['gene_delta'],tune['gene_delta'])),
        model_path=str((folder/'model.pt').relative_to(args.out)), checkpoint_sha256=c.base.sha(folder/'model.pt'),
        prediction_sha256={s:c.base.sha(folder/(s+'.npz')) for s in stage.SPLITS},
        teacher_keys_sha256=c.base.sha(CALIBRATED/'teacher25/keys.npz'),
        control_training_exact=control, **diagnostics(model,ctx,keys,predictions))
    if control: assert abs(row['TUNE_PD']-BASELINE_TUNE) < 1e-12
    c.write(folder/'prediction_freeze.json',row); recipe.emit('TUNE_CHECKPOINT',row)
    return row


def run(args):
    ctx, fit, keys, episode = load(); rows = []
    for arm, space, weight in ARMS:
        model = recipe.TransferStudent(SOURCE,SEED,True); opt = calibration.optimizer(model,.3)
        gen = torch.Generator(device='cuda').manual_seed(SEED+29)
        episode_gen = torch.Generator(device='cuda').manual_seed(SEED+7441)
        folder = args.out/'arms'/arm; folder.mkdir(parents=True)
        history = []
        for epoch in range(1,17):
            lr = .001 if epoch<=8 else .0003
            for group in opt.param_groups: group['lr'] = lr*group['multiplier']
            model.train(); order = torch.randperm(len(keys),generator=gen,device='cuda'); sums = {}
            for start in range(0,len(keys),128):
                idx = order[start:start+128]; hidden = episode.hide(idx,episode_gen)
                total,parts = loss(model,ctx,fit,keys,idx,episode,hidden,space,weight)
                opt.zero_grad(set_to_none=True); total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); opt.step()
                for key,value in parts.items(): sums[key] = sums.get(key,0.)+len(idx)*float(value.detach())
            row = dict(epoch=epoch,**{key:value/len(keys) for key,value in sums.items()})
            history.append(row); c.write(folder/'history.json',history)
            if epoch in (1,8,16): recipe.emit('STUDENT',dict(arm=arm,**row))
        rows.append(record(args,model,opt,ctx,keys,arm,space,weight))
        c.write(args.out/'tune_progress.json',rows)
        del model,opt; gc.collect(); torch.cuda.empty_cache()
    selected = max(rows,key=lambda r:r['TUNE_PD'])
    c.write(args.out/'tune_selection.json',dict(selected=selected, selection_split='TUNE', HOLD_used=False))
    selection_sha = c.base.sha(args.out/'tune_selection.json')
    hold = c.load(SOURCE/'active/parent/labels/hold.npz')
    for row in rows:
        path = args.out/row['model_path']; pred = c.load(path.parent/'hold.npz')
        np.testing.assert_array_equal(pred['perts'],hold['perts'])
        row['HOLD_PD'] = float(c.panel.pearson_delta(pred['gene_delta'],hold['gene_delta']))
        row['delta_HOLD'] = row['HOLD_PD']-BASELINE_HOLD
        row['delta_TUNE'] = row['TUNE_PD']-BASELINE_TUNE
        if row['arm']=='raw1': assert abs(row['HOLD_PD']-BASELINE_HOLD)<1e-12
        c.write(path.parent/'result.json',row); recipe.emit('RESULT',row)
    assert c.base.sha(args.out/'tune_selection.json') == selection_sha
    c.write(args.out/'results.json',rows)
    c.write(args.out/'summary.json',dict(selected=selected,selection_sha256=selection_sha,
        baseline=dict(TUNE_PD=BASELINE_TUNE,HOLD_PD=BASELINE_HOLD), fixed_epochs=16,
        single_seed=True, all_arms_complete=True, number_of_arms=len(ARMS),
        gradient_routing_followup=args.route_retrieval_only, production_pointers_changed=False))


def verify(args):
    assert hashes() == c.panel.read_json(args.out/'input_references.json')['files']
    ctx,fit,keys,episode = load(); rows = c.panel.read_json(args.out/'results.json')
    assert len(rows)==len(ARMS) and c.panel.read_json(args.out/'preflight.json')['verified']
    for row in rows:
        path = args.out/row['model_path']; assert c.base.sha(path)==row['checkpoint_sha256']
        saved = torch.load(path,map_location='cuda',weights_only=True)
        model = recipe.TransferStudent(SOURCE,SEED,True); model.load_state_dict(saved['state_dict'])
        pred = recipe.predict(model,ctx,keys)
        for split in stage.SPLITS:
            assert c.base.sha(path.parent/(split+'.npz'))==row['prediction_sha256'][split]
            for key,value in c.load(path.parent/(split+'.npz')).items():
                np.testing.assert_array_equal(pred[split][key],value)
        del model,saved; gc.collect(); torch.cuda.empty_cache()
    assert rows[0]['control_training_exact']
    assert c.base.sha(args.out/'tune_selection.json')==c.panel.read_json(args.out/'summary.json')['selection_sha256']
    c.write(args.out/'runner_verification.json',dict(verified=True,checkpoints_replayed=len(rows),
        prediction_replay_max_error=0., baseline_model_optimizer_predictions_exact=True,
        source_hashes_unchanged=True, TUNE_selection_frozen_before_HOLD=True))
    recipe.emit('VERIFIED',{'checkpoints':len(rows)})


def main():
    global ARMS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','preflight','run','verify'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--route-retrieval-only',action='store_true'); args = parser.parse_args()
    if args.route_retrieval_only:
        ARMS=(('raw1','raw',1.),('metric_stop2','metric_stop',2.),('metric_stop1','metric_stop',1.))
    stage.t.s.a.b.guard(); c.base.seed_all(SEED); stage.d.PRESERVE_QUERY_CORE = True
    c.a.frozen.representations = stage.representations
    torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__': main()
