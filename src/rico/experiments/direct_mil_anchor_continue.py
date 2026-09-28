"""Continue response-supervised students with frozen control/anchored teachers.

This resumes the exact fresh-training checkpoints and AdamW moments at student16.
It is continuation, not a new random initialization and not old-model imitation.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from rico.experiments import direct_mil_teacher_anchor_confirm as anchor

cross, prior, core, base = anchor.cross, anchor.prior, anchor.core, anchor.base
sha, write, emit, cpu = anchor.sha, anchor.write, anchor.emit, anchor.cpu
ROOT = Path('/home/machina/rico-controlstate-stopping-experiment')
PARENTS = {
    123460: ('teacher_anchor', '36394624253-1'),
    123461: ('teacher_anchor', '36394624253-1'),
    123462: ('teacher_anchor_confirm', '36395019174-1'),
}
STUDENT_SEEDS = (123460, 123461)
MODES = ('control', 'coordinate1')
ARMS = {f'{m}_t{t}_s{s}': dict(mode=m, teacher_seed=t, student_seed=s)
        for m in MODES for t in PARENTS for s in STUDENT_SEEDS}
EPOCHS = (16, 20, 24, 28, 32)


def make_model(device, mode, teacher_seed, student_seed):
    return anchor.make_model(device, mode, teacher_seed, student_seed)


def optimizer(model):
    scorer = [p for n, p in model.named_parameters() if not n.startswith(('teacher.', 'student.'))]
    return torch.optim.AdamW([
        dict(params=model.student.parameters(), weight_decay=.0001),
        dict(params=scorer, weight_decay=0.),
    ], lr=.001, fused=True)


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    return a == b


def summary(rows, epoch):
    chosen = [r for r in rows if r['student_epoch'] == epoch]
    result = {}
    for mode in MODES:
        rr = [r for r in chosen if r['mode'] == mode]
        result[mode] = dict(mean_HOLD=float(np.mean([r['hold_PD'] for r in rr])),
                            worst_HOLD=min(r['hold_PD'] for r in rr),
                            best_HOLD=max(r['hold_PD'] for r in rr),
                            mean_TUNE=float(np.mean([r['tune_PD'] for r in rr])))
    lookup = {(r['mode'], r['teacher_seed'], r['student_seed']): r for r in chosen}
    paired = [dict(teacher_seed=t, student_seed=s,
                   HOLD_delta=lookup['coordinate1', t, s]['hold_PD']-lookup['control', t, s]['hold_PD'],
                   TUNE_delta=lookup['coordinate1', t, s]['tune_PD']-lookup['control', t, s]['tune_PD'])
              for t in PARENTS for s in STUDENT_SEEDS]
    return dict(student_epoch=epoch, rows=chosen, summary=result, paired=paired)


def save(out, model, opt, generator, data, arm, epoch, rows, records):
    fit, context, graph, truth, shifts, decoder = data
    name = f'{arm}_student{epoch}'
    path = 'checkpoints/'+name+'.pt'
    config = ARMS[arm]
    torch.save(dict(state_dict=cpu(model.state_dict()), optimizer=cpu(opt.state_dict()),
                    shuffle_generator_state=generator.get_state().cpu(), config=config,
                    student_epoch=epoch), out/path)
    metrics, predictions, keys = cross.evaluate(model, *data)
    expected = np.load(out/'teachers'/config['mode']/str(config['teacher_seed'])/'keys.npy')
    np.testing.assert_array_equal(keys, expected)
    for split, value in predictions.items():
        np.savez_compressed(out/'predictions'/(name+'_'+split+'.npz'), **value)
    row = dict(config=name, arm=arm, student_epoch=epoch, active_models=1, **config, **metrics)
    rows.append(row)
    records.append(dict(config=name, path=path, sha256=sha(out/path)))
    emit('CHECKPOINT', row)
    return row


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    for name in ('checkpoints', 'predictions', 'teachers', 'parents'):
        (out/name).mkdir()
    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device('cuda')
    data = prior.load_inputs(out, device)
    fit = data[0]
    write(out/'protocol.json', dict(
        arms=ARMS, teacher_epochs=15, student_start_epoch=16, student_end_epoch=32,
        saved_student_epochs=EPOCHS, primary_endpoint=32, secondary_endpoint=24,
        continuation_lr=.0001, metric_lr=.00001, optimizer='Resume AdamW moments; no reset',
        shuffle='Recreate prior.SEED+29 generator and advance through the exact first16 permutations',
        supervision='Measured FIT responses plus the same response-supervised teacher from the original fresh run',
        initialization='Resume hash-pinned fresh response-supervised checkpoints; not a new initialization',
        old_predictor_supervision=False, joint_updates=0, teacher_frozen=True,
        HOLD_used_for_development=True, HOLD_used_for_checkpoint_selection=False, ensembles=False))
    parents = {}
    for name, run_id in sorted(set(PARENTS.values())):
        source = ROOT/name/run_id
        report = Path('reports')/(name+'_20260928')
        manifest = json.loads((report/'model_manifest.json').read_text())
        assert manifest == json.loads((source/'model_manifest.json').read_text())
        result = json.loads((report/'results.json').read_text())
        assert result == json.loads((source/'results.json').read_text())
        input_names = json.loads((out/'input_reuse.json').read_text())['files']
        for input_name in input_names:
            assert sha(out/input_name) == manifest['files_sha256'][input_name], input_name
        for n in ('model_manifest.json', 'results.json', 'runner_verification.json', 'cloud_results.ref.json'):
            dest = out/'parents'/run_id/n
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(report/n, dest)
        parents[name, run_id] = source, manifest, result
    rows, records, history, origins, checks = [], [], [], [], []
    for arm, config in ARMS.items():
        mode, t, s = (config[k] for k in ('mode', 'teacher_seed', 'student_seed'))
        source, manifest, previous = parents[PARENTS[t]]
        name = arm+'_student16'
        rec = next(x for x in manifest['checkpoints'] if x['config'] == name)
        assert sha(source/rec['path']) == rec['sha256']
        for n in ('keys.npy', 'epoch15.pt', 'training.json'):
            path = f'teachers/{mode}/{t}/{n}'
            assert sha(source/path) == manifest['files_sha256'][path]
            (out/path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source/path, out/path)
        model = make_model(device, **config)
        payload = torch.load(source/rec['path'], map_location=device, weights_only=True)
        assert payload['config'] == config and payload['student_epoch'] == 16
        model.load_state_dict(payload['state_dict'])
        model.teacher.requires_grad_(False)
        opt = optimizer(model)
        opt.load_state_dict(payload['optimizer'])
        assert equal_tree(opt.state_dict(), payload['optimizer'])
        assert not any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.student.modules())
        frozen = copy.deepcopy(cpu(model.teacher.state_dict()))
        generator = torch.Generator(device=device).manual_seed(prior.SEED+29)
        for _ in range(16):
            torch.randperm(len(fit['memory']), generator=generator, device=device)
        model.eval()
        with torch.no_grad():
            keys, _ = core.teacher_outputs(model, fit)
        initial = save(out, model, opt, generator, data, arm, 16, rows, records)
        old = next(r for r in previous['rows'] if r['config'] == name)
        error = max(abs(initial[k]-old[k]) for k in ('hold_PD', 'tune_PD', 'fit_loss', 'temperature'))
        assert error == 0, (arm, error)
        checks.append(dict(arm=arm, reproduced_start_max_error=error, optimizer_moments_equal=True))
        origins.append(dict(arm=arm, source=str(source), checkpoint=rec))
        for epoch in range(17, 33):
            opt.param_groups[0]['lr'] = .0001
            opt.param_groups[1]['lr'] = .00001
            model.train(); model.teacher.eval()
            order = torch.randperm(len(keys), generator=generator, device=device)
            total = 0.
            for start in range(0, len(order), 128):
                idx = order[start:start+128]
                loss, _ = prior.student_terms(model, fit, keys, idx)
                opt.zero_grad(set_to_none=True); loss.backward()
                assert all(p.grad is None for p in model.teacher.parameters())
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                total += len(idx)*float(loss.detach())
            history.append(dict(arm=arm, epoch=epoch, minibatch_loss=total/len(keys), lr=.0001))
            if epoch in EPOCHS:
                assert cross.equal_state(cpu(model.teacher.state_dict()), frozen)
                save(out, model, opt, generator, data, arm, epoch, rows, records)
                write(out/'progress.json', dict(rows=rows, history=history))
        del model, opt
    write(out/'continuation_origins.json', origins)
    write(out/'preflight.json', dict(verified=True, starting_checkpoints_reproduce_exactly=True,
        optimizer_moments_restored=True, teacher_frozen_verified=True, shuffle_state_reconstructed=True,
        no_old_predictor_supervision=True, rows=checks))
    write(out/'results.json', dict(rows=rows, history=history, primary=summary(rows, 32),
        secondary=summary(rows, 24), baseline=summary(rows, 16),
        no_old_predictor_supervision=True, HOLD_used_for_checkpoint_selection=False))
    write(out/'model_manifest.json', dict(checkpoints=records, files_sha256={
        str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()}))
    emit('COMPLETE', summary(rows, 32)['summary'])


def verify(out):
    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device('cuda')
    manifest = json.loads((out/'model_manifest.json').read_text())
    result = json.loads((out/'results.json').read_text())
    for name, digest in manifest['files_sha256'].items():
        assert sha(out/name) == digest, name
    data = core.load_saved(out, device)
    errors = {}
    for rec in manifest['checkpoints']:
        payload = torch.load(out/rec['path'], map_location=device, weights_only=True)
        config = payload['config']
        model = make_model(device, **config)
        model.load_state_dict(payload['state_dict'])
        metrics, predictions, keys = cross.evaluate(model, *data)
        row = next(r for r in result['rows'] if r['config'] == rec['config'])
        expected = np.load(out/'teachers'/config['mode']/str(config['teacher_seed'])/'keys.npy')
        errors[row['config']+'/keys'] = float(np.abs(keys-expected).max())
        for field, value in metrics.items():
            errors[row['config']+'/'+field] = abs(value-row[field])
        for split in ('tune', 'hold'):
            with np.load(out/'predictions'/(row['config']+'_'+split+'.npz'), allow_pickle=False) as z:
                for field, value in predictions[split].items():
                    errors[row['config']+'/'+split+'/'+field] = float(np.abs(value-z[field]).max())
    assert max(errors.values()) <= 1e-6
    checks = json.loads((out/'preflight.json').read_text())
    assert checks['verified'] and checks['starting_checkpoints_reproduce_exactly']
    write(out/'runner_verification.json', dict(verified=True, fresh_process=True,
        continuation_verified=True, no_old_predictor_supervision=True, teacher_frozen_verified=True,
        model_count=len(manifest['checkpoints']), max_error=max(errors.values()), errors=errors))
    emit('VERIFIED', dict(models=len(manifest['checkpoints']), max_error=max(errors.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'verify'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    globals()[args.command](args.out)


if __name__ == '__main__':
    main()
