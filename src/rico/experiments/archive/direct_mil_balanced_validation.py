"""Bounded balanced304 continuation and two fixed-teacher student replications."""
from __future__ import annotations

import argparse
import csv
import gc
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from rico.experiments.archive import direct_mil_balance_probes as b
from rico.experiments.archive.direct_mil_error_profiles import metrics, summary

direct, previous, recipe, stage, c = b.direct, b.previous, b.recipe, b.stage, b.c
BASE = stage.ROOT/'direct_mil_balance_probes/36550500694-1'
BASE_MODEL = BASE/'joint/C_balance_pre/epoch16/model.pt'
PIN = Path('configs/frozen_direct_mil_balanced304_baseline_2026-09-29.json')
SEEDS = (123460, 123461, 123462)


def make(seed):
    direct.SEED = seed
    model = b.model_for('C_balance_pre')
    assert not any(isinstance(m, torch.nn.modules.dropout._DropoutNd) for m in model.modules())
    return model


def inputs():
    result = b.references()
    pin = c.panel.read_json(PIN)
    assert c.base.sha(BASE_MODEL) == pin['artifacts']['student']['sha256']
    result[str(BASE_MODEL)] = c.base.sha(BASE_MODEL)
    result[str(PIN)] = c.base.sha(PIN)
    for name in ('profile_definition.json', 'profile_groups.npz', 'frozen_query_episodes.pt'):
        result[str(BASE/name)] = c.base.sha(BASE/name)
    return result


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=False)
    assert c.panel.read_json(BASE/'runner_verification.json')['verified']
    assert c.panel.read_json(BASE/'cloud_results.ref.json')['all_cloud_files_verified']
    c.write(args.out/'input_references.json', dict(files=inputs(), baseline=c.panel.read_json(PIN)))
    for name in ('profile_definition.json', 'profile_groups.npz'):
        shutil.copyfile(BASE/name, args.out/name)
    c.write(args.out/'protocol.json', dict(source_commit=os.environ['GITHUB_SHA'], run_id=os.environ['GITHUB_RUN_ID'],
        canonical_seed=SEEDS[0], additional_student_seeds=list(SEEDS[1:]), teacher_seed=123460, teacher_epochs=25,
        continuation='Load frozen model and Adam state; regenerate and check all192 prior shuffle/withholding episodes against archived tensors; continue17-32',
        stochastic_forward=False, selection='Maximum canonical TUNE PD at16 versus32; exact tie favors16. Freeze duration before seed replications and new HOLD scoring.',
        seed_policy='Two fresh students at the selected duration; no best-seed selection, ensemble, teacher refit or adaptive budget extension',
        lr=dict(epochs1_8=.001, epochs9_16=.0003, epochs17_32=.0001, matrix_multiplier=.3, temperature_multiplier=.1, log_ratio_multiplier=30.),
        continuation_schedule='Existing full-transfer32 schedule; W/temp/ratio inherit the same multipliers',
        unchanged='C pre-normalization learned balance; full176; frozen25 teacher; graph/GenePT;20% coherent donor hiding; losses; decoder; shift10000; gain1',
        diagnostics='Same fixed FIT128 probe/mask across seeds and epochs; relative gradients/norms, first-step updates, scale trajectory, and post-selection magnitude/family errors',
        fitting='FIT only', selection_split='TUNE', HOLD_is_independent_test=False, baseline_pointer_changed=False))
    recipe.emit('PREPARED', dict(continuations=1, fresh_students=2))


def generators(seed):
    return (torch.Generator(device='cuda').manual_seed(seed+29),
            torch.Generator(device='cuda').manual_seed(seed+7441))


def advance_streams(episode, n, seed):
    order_gen, hide_gen = generators(seed)
    cache = torch.load(BASE/'frozen_query_episodes.pt', map_location='cpu', weights_only=True)
    assert len(cache) == 16
    steps = 0
    for epoch in range(16):
        order = torch.randperm(n, generator=order_gen, device='cuda')
        for step, start in enumerate(range(0, n, 128)):
            idx = order[start:start+128]
            hidden = episode.hide(idx, hide_gen)
            assert torch.equal(idx.cpu(), cache[epoch][step]['idx'])
            assert torch.equal(hidden.cpu(), cache[epoch][step]['hidden'])
            steps += 1
    del cache
    return order_gen, hide_gen, steps


def probe_indices(n):
    return torch.randperm(n, device='cuda', generator=torch.Generator(device='cuda').manual_seed(SEEDS[0]+8701))[:128]


def load_base():
    saved = torch.load(BASE_MODEL, map_location='cpu', weights_only=True)
    model = make(SEEDS[0]); model.load_state_dict(saved['state_dict'])
    opt = b.optimizer(model, True); opt.load_state_dict(saved['optimizer'])
    assert previous.calibration.equal(model.state_dict(), saved['state_dict'])
    assert previous.calibration.equal(opt.state_dict(), saved['optimizer'])
    return model, opt


def preflight(args):
    ctx, fit, keys, episode = previous.load()
    model, opt = load_base()
    expected = c.panel.read_json(PIN)
    for split, arrays in recipe.predict(model, ctx, keys).items():
        assert c.base.sha(BASE_MODEL.parent/f'{split}.npz') == expected['artifacts'][split+'_prediction']['sha256']
        for name, value in c.load(BASE_MODEL.parent/f'{split}.npz').items():
            np.testing.assert_array_equal(arrays[name], value)
    _, _, steps = advance_streams(episode, len(keys), SEEDS[0])
    named = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    included = [id(p) for g in opt.param_groups for p in g['params']]
    assert len(included) == len(set(included)) and set(included) == {id(p) for _,p in named}
    idx = probe_indices(len(keys))
    diag = b.diagnostic(model, ctx, fit, keys, episode, idx, 16, True)
    old = c.panel.read_json(BASE/'joint/C_balance_pre/diagnostics.json')[-1]
    assert diag == old, 'Restored diagnostic changed'
    state = (torch.get_rng_state(), torch.cuda.get_rng_state())
    hidden = episode.hide(idx, torch.Generator(device='cuda').manual_seed(SEEDS[0]+8871))
    model.train()
    total, _, _, _ = b.objective(model, ctx, fit, keys, idx, episode, hidden, joint=True)
    opt.zero_grad(set_to_none=True); total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    opt.step()
    assert torch.equal(state[0], torch.get_rng_state()) and torch.equal(state[1], torch.cuda.get_rng_state()), 'Untracked global RNG draw'
    c.write(args.out/'preflight.json', dict(verified=True, baseline_prediction_error=0., model_and_Adam_exact=True,
        baseline_diagnostic_exact=True, prior_stream_steps_exact=steps, optimizer_coverage=True,
        train_forward_backward_step_consumes_no_global_rng=True, no_dropout=True))
    recipe.emit('PREFLIGHT', dict(verified=True, checked_stream_steps=steps))


def record(args, model, opt, ctx, keys, seed, epoch, diags, order_gen, hide_gen):
    folder = args.out/'arms'/f's{seed}'/f'epoch{epoch}'; folder.mkdir(parents=True)
    torch.save(dict(state_dict=stage.cpu(model.state_dict()), optimizer=stage.cpu(opt.state_dict()),
        seed=seed, epoch=epoch, configuration=b.ARMS['C_balance_pre'],
        order_generator=order_gen.get_state(), withholding_generator=hide_gen.get_state(),
        cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), folder/'model.pt')
    pred = recipe.predict(model, ctx, keys)
    for split in stage.SPLITS: c.save(folder/f'{split}.npz', **pred[split])
    truth = c.load(b.SOURCE/'active/parent/labels/tune.npz')
    np.testing.assert_array_equal(truth['perts'], pred['tune']['perts'])
    row = dict(arm=f's{seed}_e{epoch}', seed=seed, student_epochs=epoch,
        TUNE_PD=float(c.panel.pearson_delta(pred['tune']['gene_delta'], truth['gene_delta'])),
        model_path=str((folder/'model.pt').relative_to(args.out)), checkpoint_sha256=c.base.sha(folder/'model.pt'),
        prediction_sha256={s:c.base.sha(folder/f'{s}.npz') for s in stage.SPLITS}, final_diagnostic=diags[-1])
    c.write(folder/'prediction_freeze.json', row)
    recipe.emit('TUNE_CHECKPOINT', {k:row[k] for k in ('seed','student_epochs','TUNE_PD')})
    return row


def train(args, seed, end, resume=False):
    ctx, fit, keys, episode = previous.load()
    folder = args.out/'arms'/f's{seed}'; folder.mkdir(parents=True, exist_ok=True)
    if resume:
        model, opt = load_base()
        order_gen, hide_gen, _ = advance_streams(episode, len(keys), seed)
        start = 17
        history = c.panel.read_json(BASE/'joint/C_balance_pre/history.json')
        diags = c.panel.read_json(BASE/'joint/C_balance_pre/diagnostics.json')
    else:
        model = make(seed); opt = b.optimizer(model, True)
        order_gen, hide_gen = generators(seed)
        start = 1; history = []
        diags = [b.diagnostic(model, ctx, fit, keys, episode, probe_indices(len(keys)), 0, True)]
    named = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    groups = direct.parameter_groups(named)
    for epoch in range(start, end+1):
        lr = .001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
        for group in opt.param_groups: group['lr'] = lr*group['multiplier']
        model.train(); order = torch.randperm(len(keys), device='cuda', generator=order_gen)
        sums = {}; norms = []; gate_start = float(model.log_family_interaction_ratio.detach())
        for step, offset in enumerate(range(0, len(keys), 128)):
            idx = order[offset:offset+128]; hidden = episode.hide(idx, hide_gen)
            total, parts, _, _ = b.objective(model, ctx, fit, keys, idx, episode, hidden, joint=True)
            opt.zero_grad(set_to_none=True); total.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_([p for _,p in named], 5., error_if_nonfinite=True)))
            if step==0: before = [p.detach().clone() for _,p in named]
            opt.step()
            if step==0: update = direct.group_stats([p.detach()-v for (_,p),v in zip(named,before)], named, groups)
            for name,value in parts.items(): sums[name] = sums.get(name,0.)+len(idx)*float(value.detach())
        history.append(dict(epoch=epoch, lr=lr, losses={k:v/len(keys) for k,v in sums.items()},
            clipped_steps=sum(v>5 for v in norms), max_gradient_norm=max(norms), first_step_updates=update,
            log_ratio_start=gate_start, log_ratio_end=float(model.log_family_interaction_ratio.detach())))
        diags.append(b.diagnostic(model, ctx, fit, keys, episode, probe_indices(len(keys)), epoch, True))
        c.write(folder/'history.json', history); c.write(folder/'diagnostics.json', diags)
        if epoch in (1,8,16,17,24,32):
            recipe.emit('EPOCH', dict(seed=seed, epoch=epoch, ratio=diags[-1]['geometry']['family_interaction_ratio'],
                retrieval=diags[-1]['losses']['coefficient']+diags[-1]['losses']['correlation']))
    row = record(args, model, opt, ctx, keys, seed, end, diags, order_gen, hide_gen)
    del model,opt,ctx,fit,keys,episode; gc.collect(); torch.cuda.empty_cache()
    return row


def continuation(args):
    assert c.panel.read_json(args.out/'preflight.json')['verified']
    folder = args.out/'arms'/f's{SEEDS[0]}'/'epoch16'
    shutil.copytree(BASE_MODEL.parent, folder)
    # Keep the old result out of new selection files; baseline HOLD was already known.
    (folder/'result.json').unlink()
    row16 = c.panel.read_json(folder/'prediction_freeze.json')
    row16.update(arm=f's{SEEDS[0]}_e16', seed=SEEDS[0], student_epochs=16, model_path=str((folder/'model.pt').relative_to(args.out)))
    row16.pop('phase',None)
    c.write(folder/'prediction_freeze.json', row16)
    row32 = train(args, SEEDS[0], 32, resume=True)
    rows = [row16,row32]
    winner = max(rows,key=lambda r:(r['TUNE_PD'],-r['student_epochs']))
    c.write(args.out/'duration_selection.json', dict(selected=winner, candidates=rows, selection_split='TUNE',
        new_HOLD_read=False, additional_seeds=list(SEEDS[1:]), no_seed_selection=True))
    recipe.emit('DURATION_SELECTED', dict(epochs=winner['student_epochs'], TUNE_PD=winner['TUNE_PD']))


def seeds(args):
    selection = c.panel.read_json(args.out/'duration_selection.json')
    selection_sha = c.base.sha(args.out/'duration_selection.json')
    rows = selection['candidates'].copy()
    for seed in SEEDS[1:]:
        rows.append(train(args, seed, selection['selected']['student_epochs']))
        c.write(args.out/'seed_progress.json', rows)
    c.write(args.out/'prediction_freeze.json', dict(rows=rows, duration_selection_sha256=selection_sha,
        HOLD_scored=False, canonical_seed_fixed=SEEDS[0]))
    hold = c.load(b.SOURCE/'active/parent/labels/hold.npz')
    for row in rows:
        folder = (args.out/row['model_path']).parent
        pred = c.load(folder/'hold.npz'); np.testing.assert_array_equal(pred['perts'], hold['perts'])
        row['HOLD_PD'] = float(c.panel.pearson_delta(pred['gene_delta'],hold['gene_delta']))
        c.write(folder/'result.json',row)
        recipe.emit('RESULT',{k:row[k] for k in ('seed','student_epochs','TUNE_PD','HOLD_PD')})
    assert c.base.sha(args.out/'duration_selection.json') == selection_sha
    selected_rows = [r for r in rows if r['student_epochs']==selection['selected']['student_epochs']]
    c.write(args.out/'results.json',rows)
    c.write(args.out/'summary.json',dict(selected_epochs=selection['selected']['student_epochs'],
        canonical=next(r for r in selected_rows if r['seed']==SEEDS[0]),
        seeds=[{k:r[k] for k in ('seed','TUNE_PD','HOLD_PD')} for r in selected_rows],
        aggregate={s:dict(mean=float(np.mean([r[s] for r in selected_rows])),
            std=float(np.std([r[s] for r in selected_rows],ddof=1)),
            minimum=min(r[s] for r in selected_rows),maximum=max(r[s] for r in selected_rows)) for s in ('TUNE_PD','HOLD_PD')},
        teacher_fixed=True, independent_full_pipeline_replications=False, duration_selection_sha256=selection_sha,
        baseline_pointer_changed=False, HOLD_is_independent_test=False))
    profiles(args,rows)


def profiles(args,rows):
    from scipy.stats import spearmanr
    definition = c.panel.read_json(args.out/'profile_definition.json'); groups = c.load(args.out/'profile_groups.npz')
    directory = args.out/'error_profiles'; directory.mkdir()
    index = []
    for split in stage.SPLITS:
        truth = c.load(b.SOURCE/'active/parent/labels'/f'{split}.npz'); perts = truth['perts']
        np.testing.assert_array_equal(perts, groups['perts_'+split])
        reference = c.load(BASE_MODEL.parent/f'{split}.npz'); np.testing.assert_array_equal(perts,reference['perts'])
        rv = metrics(reference['gene_delta'], truth['gene_delta'])
        bands = np.searchsorted(definition['FIT_response_RMS_quintile_boundaries'],rv['observed_RMS'],side='right')
        masks = {'all':np.ones(len(perts),bool)}
        masks.update({f'response_magnitude_Q{i+1}':bands==i for i in range(5)})
        masks.update({f'Family64_neighborhood_{i}':groups['cluster_'+split]==i for i in range(8)})
        members = defaultdict(list)
        for i,pert in enumerate(perts):
            for name in definition['records'][str(pert)]['groups']: members[name].append(i)
        for name,indices in members.items():
            mask=np.zeros(len(perts),bool); mask[indices]=True; masks['HGNC: '+name]=mask
        for row in rows:
            pred=c.load((args.out/row['model_path']).parent/f'{split}.npz')
            np.testing.assert_array_equal(perts,pred['perts'])
            values=metrics(pred['gene_delta'],truth['gene_delta'])
            values['delta_PD_vs_frozenC16']=values['PearsonDelta']-rv['PearsonDelta']
            values['delta_relative_RMSE_vs_frozenC16']=values['relative_RMSE']-rv['relative_RMSE']
            name=row['arm']+'_'+split
            with (directory/(name+'.csv')).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['perturbation','HGNC_groups','Family64_neighborhood','magnitude_quintile',*values]); writer.writeheader()
                for i,pert in enumerate(perts):
                    writer.writerow(dict(perturbation=str(pert),HGNC_groups=' | '.join(definition['records'][str(pert)]['groups']),
                        Family64_neighborhood=int(groups['cluster_'+split][i]),magnitude_quintile=int(bands[i])+1,
                        **{k:float(v[i]) for k,v in values.items()}))
            association={}
            for k in ('PearsonDelta','relative_RMSE','delta_PD_vs_frozenC16'):
                rho=spearmanr(rv['observed_RMS'],values[k]).statistic
                association[k]=float(rho) if np.isfinite(rho) else None
            result=dict(seed=row['seed'],epoch=row['student_epochs'],split=split,
                groups={n:v for n,m in masks.items() if (v:=summary(values,m)) is not None},
                magnitude_spearman=association, reference='Frozen canonical C16; seed comparisons are not matched treatment effects',
                limitation='Descriptive overlapping strata; unadjusted intervals; HOLD is a development endpoint')
            c.write(directory/(name+'.json'),result)
            index.append(dict(arm=row['arm'],split=split,all=result['groups']['all'],summary_file=name+'.json',csv_file=name+'.csv'))
    c.write(directory/'index.json',dict(profiles=index,definition_sha256=c.base.sha(args.out/'profile_definition.json')))


def verify(args):
    assert inputs()==c.panel.read_json(args.out/'input_references.json')['files']
    freeze=c.panel.read_json(args.out/'prediction_freeze.json')
    assert freeze['duration_selection_sha256']==c.base.sha(args.out/'duration_selection.json')
    ctx,fit,keys,episode=previous.load()
    rows=c.panel.read_json(args.out/'results.json'); assert len(rows)==4
    for row in rows:
        path=args.out/row['model_path']; assert c.base.sha(path)==row['checkpoint_sha256']
        model=make(row['seed']); saved=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(saved['state_dict']); opt=b.optimizer(model,True); opt.load_state_dict(saved['optimizer'])
        assert previous.calibration.equal(opt.state_dict(),saved['optimizer'])
        for split,pred in recipe.predict(model,ctx,keys).items():
            assert c.base.sha(path.parent/f'{split}.npz')==row['prediction_sha256'][split]
            for k,v in c.load(path.parent/f'{split}.npz').items(): np.testing.assert_array_equal(pred[k],v)
        del model,opt; gc.collect(); torch.cuda.empty_cache()
    c.write(args.out/'runner_verification.json',dict(verified=True,checkpoints_replayed=4,prediction_replay_max_error=0.,
        optimizer_reload_exact=True,source_hashes_unchanged=True,canonical_duration_selected_before_new_HOLD=True,
        fresh_student_seeds=2,teacher_refit=False,baseline_pointer_changed=False))
    recipe.emit('VERIFIED',dict(checkpoints=4))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('phase',choices=('prepare','preflight','continuation','seeds','verify'))
    p.add_argument('--out',type=Path,required=True); args=p.parse_args()
    stage.t.s.a.b.guard(); c.base.seed_all(SEEDS[0]); stage.d.PRESERVE_QUERY_CORE=True
    c.a.frozen.representations=stage.representations; torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__': main()
