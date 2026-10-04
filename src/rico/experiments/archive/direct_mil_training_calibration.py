"""Bounded 2x3 calibration of FiLM teacher duration and biological-head LR."""
from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_full_transfer as recipe

c, stage = recipe.c, recipe.stage
SOURCE = stage.ROOT/'direct_mil_full_transfer/36539353635-1'
SEED = 123460
RATES = (3., .3, .03)
EPOCHS = (16, 32)


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a.detach().cpu(), b.detach().cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def source_hashes():
    paths = {r['path']:r['sha256'] for r in c.panel.read_json(SOURCE/'source_receipts.json')['files']}
    paths.update({'graph/'+name:sha for name,sha in c.panel.read_json(SOURCE/'graph/manifest.json')['sha256'].items()})
    paths['control_identity.npz'] = recipe.CONTROL_SHA
    rows = c.panel.read_json(SOURCE/'results.json')
    paths['teacher/keys.npz'] = rows[0]['teacher_keys_sha256']
    for epoch in EPOCHS:
        row = next(r for r in rows if r['variant']=='package_graph_genept' and r['student_epoch']==epoch)
        folder = f'arms/package_graph_genept_s{SEED}/epoch{epoch}'
        paths[folder+'/model.pt'] = row['checkpoint_sha256']
        paths.update({folder+'/'+s+'.npz':digest for s,digest in row['prediction_sha256'].items()})
    for rel,digest in paths.items():
        assert c.base.sha(SOURCE/rel) == digest, rel
    paths['teacher/teacher.pt'] = c.base.sha(SOURCE/'teacher/teacher.pt')
    paths['anchor_projection.npz'] = c.base.sha(SOURCE/'anchor_projection.npz')
    return paths


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=False)
    assert c.panel.read_json(SOURCE/'runner_verification.json')['verified']
    cloud = c.panel.read_json(SOURCE/'cloud_results.ref.json'); assert cloud['all_cloud_files_verified']
    hashes = source_hashes()
    c.write(args.out/'input_references.json', dict(source=str(SOURCE), source_run='36539353635',
        source_snapshot=cloud['snapshot'], source_snapshot_path_prefix='experiments/direct_mil_press_graph/36539661901/',
        files=hashes, no_upstream_rebuild=True))
    c.write(args.out/'protocol.json', dict(source_commit=os.environ['GITHUB_SHA'], github_run_id=os.environ['GITHUB_RUN_ID'],
        teacher_epochs=[15,25], biology_lr_multipliers=RATES, student_checkpoints=EPOCHS,
        teacher_seed=SEED, student_seed=SEED, number_of_configurations=6,
        source_teacher15_reused=True, teacher25='Fresh replay of same first15 epochs including optimizer; verify tensor-exact parity at15, continue10 epochs',
        teacher_anchor='Original weight1 through5, fade to0.1 at15; hold0.1 for16-25. No negative weight or stretched fade.',
        optimizer='Only H176->64 LR multiplier varies; W stays0.03x, temperature0.1x, existing LR decay/WD/clip/regularizers fixed',
        graph=True, GenePT=True, withhold=.2, varpro_ridge=.01,
        fixed='Same aligned cells/normalization,176+64 FiLM conditioning, graph, priors,210 coefficients, decoder, shifts, gain1',
        selection='Highest TUNE PD over the predeclared grid and checkpoints; deterministic ties favor earlier checkpoint then rate closer to3',
        HOLD_is_independent_test=False, FIT_only_parameter_updates=True,
        no_response_gain_retuning=True, no_additional_adaptive_training=True))
    recipe.emit('PREPARED', {'configurations':6,'cached_inputs':True})


def teacher(args):
    ctx, fit, bags = recipe.load(SOURCE)
    model = recipe.FilmTeacher(bags)
    coords = torch.as_tensor(c.load(SOURCE/'anchor_projection.npz')['coordinates'], dtype=torch.float32, device='cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, fused=True)
    gen = torch.Generator(device='cuda').manual_seed(SEED+91)
    folder = args.out/'teacher25'; folder.mkdir()
    original = torch.load(SOURCE/'teacher/teacher.pt', map_location='cpu', weights_only=True)['state_dict']
    original_keys = c.load(SOURCE/'teacher/keys.npz')['keys']
    history = []
    for epoch in range(1,26):
        model.eval(); bank = recipe.teacher_bank(model, fit); model.train()
        order = torch.randperm(len(bank), generator=gen, device='cuda'); sums = {}
        for start in range(0,len(bank),128):
            idx = order[start:start+128]
            # Preserve exactly the original schedule through15, then its floor.
            loss, parts = recipe.teacher_loss(model, fit, bank, idx, coords, min(epoch,15))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); opt.step()
            for k,v in parts.items(): sums[k] = sums.get(k,0.)+len(idx)*float(v.detach())
        history.append(dict(epoch=epoch, anchor_weight=1. if epoch<=5 else 1.-.9*(min(epoch,15)-5)/10,
                            **{k:v/len(bank) for k,v in sums.items()}))
        c.write(folder/'history.json', history)
        if epoch==15:
            assert equal(model.state_dict(), original), 'Teacher prefix differs from prior15-epoch training'
            model.eval(); keys = recipe.teacher_bank(model, fit)
            np.testing.assert_array_equal(keys.cpu().numpy(), original_keys)
            c.write(args.out/'teacher_prefix_verification.json', dict(verified=True, epoch15_state_max_error=0.,
                epoch15_keys_max_error=0., optimizer_not_reset=True, original_anchor_schedule_preserved=True))
            torch.save(dict(state_dict=stage.cpu(model.state_dict()), optimizer=stage.cpu(opt.state_dict()),
                            epoch=15, seed=SEED), folder/'epoch15_resume.pt')
        if epoch in (1,5,10,15,20,25): recipe.emit('TEACHER', history[-1])
    model.eval(); keys = recipe.teacher_bank(model,fit)
    torch.save(dict(state_dict=stage.cpu(model.state_dict()), optimizer=stage.cpu(opt.state_dict()),
                    epoch=25, seed=SEED), folder/'teacher.pt')
    c.save(folder/'keys.npz', keys=keys.cpu().numpy())
    recipe.emit('TEACHER_COMPLETE', {'epochs':25,'first15_exact':True})


def optimizer(model, rate):
    opt = recipe.optimizer(model)
    group = opt.param_groups[3]
    assert len(group['params'])==1 and group['params'][0] is model.core.metric.weight
    assert [g['multiplier'] for g in opt.param_groups]==[1.,.03,.1,3.]
    group['multiplier'] = rate; group['lr'] = .001*rate
    return opt


def teacher_path(out, teacher_epochs):
    return SOURCE/'teacher' if teacher_epochs==15 else out/'teacher25'


def name(teacher_epochs, rate):
    return f'teacher{teacher_epochs}_H{str(rate).replace(".", "p")}'


def record(out, model, opt, ctx, keys, teacher_epochs, rate, epoch):
    arm = name(teacher_epochs, rate)
    folder = out/'arms'/arm/f'epoch{epoch}'; folder.mkdir(parents=True)
    torch.save(dict(state_dict=stage.cpu(model.state_dict()),optimizer=stage.cpu(opt.state_dict()),
        teacher_epochs=teacher_epochs, biology_rate=rate, epoch=epoch, seed=SEED),folder/'model.pt')
    predictions = recipe.predict(model,ctx,keys)
    for s in stage.SPLITS: c.save(folder/(s+'.npz'),**predictions[s])
    # An unchanged training control verifies the new loop, RNG and optimizer.
    control = teacher_epochs==15 and rate==3.
    if control:
        old_folder = SOURCE/'arms'/f'package_graph_genept_s{SEED}'/f'epoch{epoch}'
        original = torch.load(old_folder/'model.pt',map_location='cpu',weights_only=True)
        assert equal(model.state_dict(), original['state_dict']), 'Control model drift'
        assert equal(opt.state_dict(), original['optimizer']), 'Control optimizer drift'
        for s in stage.SPLITS:
            for k,v in c.load(old_folder/(s+'.npz')).items(): np.testing.assert_array_equal(v,predictions[s][k])
    truth = c.load(SOURCE/'active/parent/labels/tune.npz')
    np.testing.assert_array_equal(truth['perts'], predictions['tune']['perts'])
    row = dict(arm=arm, teacher_epochs=teacher_epochs, biology_lr_multiplier=rate, student_epoch=epoch,
        seed=SEED, TUNE_PD=float(c.panel.pearson_delta(predictions['tune']['gene_delta'],truth['gene_delta'])),
        FIT_alignment=float(F.cosine_similarity(torch.as_tensor(predictions['fit']['student_query'],device='cuda'),keys).mean()),
        H_change_norm=float((model.core.metric.weight-model.core.metric_origin).norm().detach()),
        H_interaction_norm=float(model.core.metric.weight[:,64:].norm().detach()),
        W_change_norm=float((model.matrix-model.eye).norm().detach()), temperature=float(model.log_temperature.exp().detach()),
        control_training_tensor_exact=control, model_path=str((folder/'model.pt').relative_to(out)),
        checkpoint_sha256=c.base.sha(folder/'model.pt'),
        teacher_keys_sha256=c.base.sha(teacher_path(out,teacher_epochs)/'keys.npz'),
        prediction_sha256={s:c.base.sha(folder/(s+'.npz')) for s in stage.SPLITS})
    c.write(folder/'prediction_freeze.json',row)
    recipe.emit('TUNE_CHECKPOINT',row)
    return row


def run(args):
    ctx,fit,_ = recipe.load(SOURCE); episode = recipe.EpisodeGraph(SOURCE,ctx)
    rows = []
    for teacher_epochs in (15,25):
        keys = torch.as_tensor(c.load(teacher_path(args.out,teacher_epochs)/'keys.npz')['keys'],device='cuda')
        for rate in RATES:
            model = recipe.TransferStudent(SOURCE,SEED,True); opt = optimizer(model,rate)
            gen = torch.Generator(device='cuda').manual_seed(SEED+29)
            episode_gen = torch.Generator(device='cuda').manual_seed(SEED+7441)
            folder = args.out/'arms'/name(teacher_epochs,rate); folder.mkdir(parents=True)
            history = []
            for epoch in range(1,33):
                lr = .001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
                for group in opt.param_groups: group['lr'] = lr*group['multiplier']
                model.train(); order = torch.randperm(len(keys),generator=gen,device='cuda'); sums = {}
                for start in range(0,len(keys),128):
                    idx = order[start:start+128]; hidden = episode.hide(idx,episode_gen)
                    loss,parts = recipe.student_loss(model,ctx,fit,keys,idx,episode,hidden)
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); opt.step()
                    for k,v in parts.items(): sums[k] = sums.get(k,0.)+len(idx)*float(v.detach())
                history.append(dict(epoch=epoch,student_lr=lr,H_lr=lr*rate,W_lr=lr*.03,
                    **{k:v/len(keys) for k,v in sums.items()}))
                c.write(folder/'history.json',history)
                if epoch in EPOCHS:
                    rows.append(record(args.out,model,opt,ctx,keys,teacher_epochs,rate,epoch))
                    c.write(args.out/'tune_progress.json',rows)
            del model,opt; gc.collect(); torch.cuda.empty_cache()
    def best(rr):
        return max(rr,key=lambda r:(r['TUNE_PD'],-r['student_epoch'],-abs(math.log10(r['biology_lr_multiplier']/3.))))
    selected = best(rows)
    selection = dict(selected=selected, fixed32=best([r for r in rows if r['student_epoch']==32]),
        selection_split='TUNE', HOLD_used_for_selection=False)
    c.write(args.out/'tune_selection.json',selection)
    selection_sha = c.base.sha(args.out/'tune_selection.json')
    # All runs/checkpoint choices are frozen before opening the HOLD truth.
    hold = c.load(SOURCE/'active/parent/labels/hold.npz')
    for row in rows:
        folder = args.out/row['model_path']; folder=folder.parent
        assert c.base.sha(folder/'hold.npz')==row['prediction_sha256']['hold']
        pred=c.load(folder/'hold.npz'); np.testing.assert_array_equal(pred['perts'],hold['perts'])
        row['HOLD_PD']=float(c.panel.pearson_delta(pred['gene_delta'],hold['gene_delta']))
        row['delta_HOLD_vs_aligned_baseline']=row['HOLD_PD']-.5895896176869082
        reference = .5898657097562271 if row['student_epoch']==16 else .5897486775579318
        row['delta_HOLD_vs_same_epoch_transfer']=row['HOLD_PD']-reference
        c.write(folder/'result.json',row)
        recipe.emit('RESULT',{k:row[k] for k in ('arm','student_epoch','TUNE_PD','HOLD_PD','delta_HOLD_vs_same_epoch_transfer')})
    assert c.base.sha(args.out/'tune_selection.json')==selection_sha
    chosen=next(r for r in rows if r['arm']==selected['arm'] and r['student_epoch']==selected['student_epoch'])
    fixed32=best([r for r in rows if r['student_epoch']==32])
    c.write(args.out/'results.json',rows)
    c.write(args.out/'summary.json',dict(selected=chosen,fixed32_selected=fixed32,
        selection_sha256=selection_sha, grid_complete=True, single_seed=True,
        aligned_baseline=dict(TUNE_PD=.36634776242564815,HOLD_PD=.5895896176869082),
        gain_fixed=1.,production_pointers_changed=False))


def verify(args):
    assert source_hashes()==c.panel.read_json(args.out/'input_references.json')['files']
    ctx,fit,bags=recipe.load(SOURCE)
    model=recipe.FilmTeacher(bags)
    model.load_state_dict(torch.load(args.out/'teacher25/teacher.pt',map_location='cuda',weights_only=True)['state_dict']); model.eval()
    np.testing.assert_array_equal(recipe.teacher_bank(model,fit).cpu().numpy(),c.load(args.out/'teacher25/keys.npz')['keys'])
    del model; gc.collect();torch.cuda.empty_cache()
    rows=c.panel.read_json(args.out/'results.json'); assert len(rows)==12
    for row in rows:
        path=args.out/row['model_path']; assert c.base.sha(path)==row['checkpoint_sha256']
        saved=torch.load(path,map_location='cuda',weights_only=True)
        model=recipe.TransferStudent(SOURCE,SEED,True);model.load_state_dict(saved['state_dict'])
        key_path=teacher_path(args.out,row['teacher_epochs'])/'keys.npz'
        assert c.base.sha(key_path)==row['teacher_keys_sha256']
        keys=torch.as_tensor(c.load(key_path)['keys'],device='cuda')
        pred=recipe.predict(model,ctx,keys)
        for s in stage.SPLITS:
            assert c.base.sha(path.parent/(s+'.npz'))==row['prediction_sha256'][s]
            for k,v in c.load(path.parent/(s+'.npz')).items(): np.testing.assert_array_equal(pred[s][k],v)
        del model,saved;gc.collect();torch.cuda.empty_cache()
    summary=c.panel.read_json(args.out/'summary.json')
    assert c.base.sha(args.out/'tune_selection.json')==summary['selection_sha256']
    assert c.panel.read_json(args.out/'teacher_prefix_verification.json')['verified']
    c.write(args.out/'runner_verification.json',dict(verified=True,checkpoints_replayed=12,
        predictions_max_error=0.,teacher25_keys_exact=True,teacher15_prefix_exact=True,
        unchanged_control_training_and_optimizer_exact=True,source_hashes_unchanged=True,
        TUNE_selection_frozen_before_HOLD=True))
    recipe.emit('VERIFIED',{'checkpoints':12})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','teacher','run','verify'))
    p.add_argument('--out',required=True,type=Path);args=p.parse_args()
    stage.t.s.a.b.guard();c.base.seed_all(SEED);stage.d.PRESERVE_QUERY_CORE=True
    c.a.frozen.representations=stage.representations;torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__=='__main__':main()
