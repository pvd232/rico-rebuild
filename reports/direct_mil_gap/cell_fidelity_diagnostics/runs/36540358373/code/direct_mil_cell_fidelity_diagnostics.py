"""Read-only matched checkpoint diagnostics: cell aggregation versus student transfer.

No parameter fitting, checkpoint selection, or changes to the production freeze.
Cell splits are within FIT, whose aggregate targets supervised these models;
they measure sensitivity/reproducibility, not independent validation.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments import direct_mil_all_cell_followup as follow

p, c, t, f, d = follow.p, follow.c, follow.t, follow.f, follow.d
SOURCE = p.EXP/'36531836692-1'
NORMALIZED = p.EXP/'36537152156-1'
VARIANTS = ('baseline', 'all_cells', 'all_cells_fit_normalized')
SEEDS = (123460, 123461, 123462)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def corr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a, b = a-a.mean(1, keepdims=True), b-b.mean(1, keepdims=True)
    return (a*b).sum(1)/np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-20)


def errors(pred, truth, std):
    return {'coefficient_MSE': ((pred-truth)**2).mean(1),
            'standardized_coefficient_MSE': (((pred-truth)/std)**2).mean(1),
            'coefficient_correlation': corr(pred, truth)}


def aggregate(values, groups):
    return {name: {'n': int(mask.sum()), **{k: float(np.asarray(v)[mask].mean()) for k, v in values.items()}}
            for name, mask in groups.items()}


def cosine(a, b):
    return (a*b).sum(1)/np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-20)


def retrieve(q, keys, memory, idx, temperature=.1, extra=None):
    logits = F.normalize(q, dim=1)@F.normalize(keys, dim=1).T/temperature
    if extra is not None:
        logits = logits+extra
    logits[torch.arange(len(q), device='cuda'), idx] = -torch.inf
    weights = logits.softmax(1)
    assert float(weights[torch.arange(len(q), device='cuda'), idx].max()) == 0
    return weights@memory, weights


@torch.no_grad()
def run_native(model, identity, inp):
    bag = torch.as_tensor(inp['new_bags'], device='cuda')
    mask = torch.as_tensor(inp['masks'], device='cuda')
    keys, pred = [], []
    for start, stop, end in follow.ranges(inp['masks'], bag.shape[1]):
        k, z = model(identity[start:stop], bag[start:stop, :end], mask[start:stop, :end])
        keys.append(k.cpu().numpy()); pred.append(z.cpu().numpy())
    return np.concatenate(keys), np.concatenate(pred)


@torch.no_grad()
def run_lists(model, identity, indices, rows, raw64, mean, std):
    keys, pred = [], []
    # At most 8M per-head entries; every valid cell in each requested bag is retained.
    start = 0
    while start < len(indices):
        stop = min(start+64, len(indices))
        width = max(map(len, indices[start:stop]))
        while (stop-start)*4*width*width > 32_000_000:
            stop = start+max(1, (stop-start)//2)
            width = max(map(len, indices[start:stop]))
        bag = np.zeros((stop-start, width, 64), np.float32)
        mask = np.zeros((stop-start, width), bool)
        for j, ix in enumerate(indices[start:stop]):
            bag[j, :len(ix)] = (raw64[ix]-mean)/std
            mask[j, :len(ix)] = True
        k, z = model(identity[rows[start:stop]], torch.as_tensor(bag, device='cuda'), torch.as_tensor(mask, device='cuda'))
        keys.append(k.cpu().numpy()); pred.append(z.cpu().numpy()); start = stop
    return np.concatenate(keys), np.concatenate(pred)


def csv_write(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def paired_ci(delta, seed=88011):
    rng = np.random.default_rng(seed)
    samples = delta[rng.integers(0, len(delta), size=(2000, len(delta)))].mean(1)
    return {'mean_change': float(delta.mean()), 'paired_perturbation_bootstrap_95pct': np.quantile(samples, [.025, .975]).tolist(),
            'n_perturbations': len(delta), 'replicates': 2000,
            'scope': 'Conditional on saved models; does not cover teacher-seed uncertainty or adaptive development.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(); out = args.out
    out.mkdir(parents=True, exist_ok=False)
    t.s.a.b.guard(); d.PRESERVE_QUERY_CORE = True
    c.a.frozen.representations = p.h.representations
    torch.set_num_threads(1)
    c.base.seed_all(123460)
    started = time.monotonic()
    cells = c.load(SOURCE/'cells/full_FIT_cells.npz')
    base = c.load(SOURCE/'active/aligned_teacher_inputs.npz')
    capped = c.load(SOURCE/'inputs/baseline.npz')
    response = c.load(SOURCE/'active/parent/fixed/response_targets.npz')
    identity = torch.as_tensor(c.load(SOURCE/'active/identities'/f.MODE/'identity.npz')['identity_fit'], device='cuda')
    target = response['rebuilt_fit']; mean = target.mean(0, keepdims=True); std = np.maximum(target.std(0, keepdims=True), 1e-6)
    memory = torch.as_tensor(target, device='cuda'); idx = torch.arange(len(target), device='cuda')
    decoder = response['decoder_rebuilt']; matched = response['matched_restored_fit']
    perts = base['perts_fit'].astype(str)
    full_lists = [np.flatnonzero(cells['labels'].astype(str) == name) for name in perts]
    original_lists = [v[m] for v, m in zip(capped['indices'], capped['masks'], strict=True)]
    counts = np.array(list(map(len, full_lists))); affected = counts > 192
    groups = {'all_FIT': np.ones(len(target), bool), 'over192': affected, 'at_most192': ~affected}
    assert counts.sum() == 202537 and int(affected.sum()) == 288
    np.testing.assert_array_equal(perts, cells['perts_fit'].astype(str))
    for j, ix in enumerate(full_lists):
        assert np.isin(original_lists[j], ix).all()
    cell_means = np.stack([cells['coefficients210'][ix].mean(0) for ix in full_lists])
    mean_error = float(abs(cell_means-target).max()); assert mean_error < .003
    receipt = {'source_commit': os.environ.get('GITHUB_SHA'), 'github_run_id': os.environ.get('GITHUB_RUN_ID'),
               'reference_report_commit': 'e05b0a1b42775aaaff0785c488f98856f17484f1',
               'sources': [str(SOURCE), str(NORMALIZED)], 'files': {},
               'FIT_cells': int(counts.sum()), 'FIT_perturbations': len(target), 'affected_perturbations': int(affected.sum()),
               'cell_mean_vs_saved_target_max_error': mean_error,
               'no_parameter_fitting': True, 'production_freeze_unchanged': True,
               'cross_subset_scope': 'Disjoint cells at evaluation only; aggregate targets and upstream preprocessing used all FIT cells during training. Not independent or biological-replicate validation.'}
    for root in (SOURCE, NORMALIZED):
        for rel in ('active/parent/fixed/response_targets.npz', 'active/identities/'+f.MODE+'/identity.npz', 'cells/full_FIT_cells.npz'):
            path = root/rel; receipt['files'][str(path)] = c.base.sha(path)
    for rel in ('active/parent/fixed/response_targets.npz', 'active/identities/'+f.MODE+'/identity.npz', 'cells/full_FIT_cells.npz'):
        assert receipt['files'][str(SOURCE/rel)] == receipt['files'][str(NORMALIZED/rel)]
    protocol = {'variants': VARIANTS, 'teacher_seed': 123460, 'student_seeds': SEEDS,
                'teacher_epoch': 25, 'student_epoch': 16, 'teacher_retrieval_temperature': .1,
                'student_scorer': 'cosine query/key divided by0.2 plus4 times learned identity cosine',
                'native_and_common_input_comparisons': ['native', 'original192', 'all_cells'],
                'cell_split_repeats': 3, 'split_seed': 90721, 'split_scope': '288 FIT perturbations with more than192 cells',
                'subset_regimes': ['native_budget', 'common192'],
                'subset_targets': 'Opposite disjoint half mean of raw210 cell coefficients, standardized using unchanged FIT target moments',
                'sampling': 'Shared permutations across teachers; without replacement; no parameter updates.',
                'uncertainty': 'Paired perturbation bootstrap; not an independent test or teacher-seed confirmation.'}
    write(out/'protocol.json', protocol)
    fit_rows, student_rows, split_rows, split_stability = [], [], [], []
    teacher_report, student_report, cell_report = {}, {}, {}
    affected_rows = np.flatnonzero(affected)
    plans = []
    rng = np.random.default_rng(90721)
    for repeat in range(3):
        halves = [[], []]
        for row in affected_rows:
            order = rng.permutation(full_lists[row]); pivot = len(order)//2
            halves[0].append(order[:pivot]); halves[1].append(order[pivot:])
        plans.append(halves)
    np.savez_compressed(out/'split_plan.npz', **{f'r{r}_h{h}_indices': np.concatenate(plans[r][h]) for r in range(3) for h in range(2)},
                        **{f'r{r}_h{h}_lengths': np.array(list(map(len, plans[r][h]))) for r in range(3) for h in range(2)}, affected_rows=affected_rows)
    hold_corr = {}
    pin = c.panel.read_json(p.PIN)
    for variant in VARIANTS:
        root = NORMALIZED if variant == 'all_cells_fit_normalized' else SOURCE
        folder = root/'variants'/variant
        inp = c.load(root/'inputs'/(variant+'.npz'))
        model = p.initialize_teacher(inp, base)
        state = torch.load(folder/'teacher.pt', map_location='cuda', weights_only=True)['state_dict']
        model.load_state_dict(state); model.eval(); model.requires_grad_(False)
        saved_keys = c.load(folder/'keys.npz')['keys']
        metadata = c.panel.read_json(folder/'metadata.json')
        assert c.base.sha(folder/'teacher.pt') == metadata['checkpoint_sha256']
        assert c.base.sha(folder/'keys.npz') == metadata['keys_sha256']
        for path in (folder/'teacher.pt', folder/'keys.npz', root/'inputs'/(variant+'.npz')):
            receipt['files'][str(path)] = c.base.sha(path)
        native_keys, native_z = run_native(model, identity, inp)
        replay_error = float(abs(native_keys-saved_keys).max()); assert replay_error < 1e-6
        normal_mean, normal_std = inp['mean'], inp['std']
        common = {}
        for name, lists in [('original192', original_lists), ('all_cells', full_lists)]:
            if (name == 'original192' and variant == 'baseline') or (name == 'all_cells' and variant != 'baseline'):
                common[name] = native_keys, native_z
            else:
                common[name] = run_lists(model, identity, lists, np.arange(len(target)), cells['residual64'], normal_mean, normal_std)
        common['native'] = native_keys, native_z
        teacher_report[variant] = {'key_replay_max_error': replay_error, 'evaluations': {}}
        native_tensor = torch.as_tensor(native_keys, device='cuda')
        for name, (keys, pred_z) in common.items():
            direct = pred_z*std+mean
            direct_metrics = errors(direct, target, std)
            gene = direct@decoder.T
            direct_metrics.update(gene_MSE=((gene-matched)**2).mean(1), gene_correlation=corr(gene, matched))
            # Refresh the whole bank under this input intervention, always self excluded.
            kk = torch.as_tensor(keys, device='cuda')
            retr, weights = retrieve(kk, kk, memory, idx)
            retr_np = retr.cpu().numpy()
            rm = errors(retr_np, target, std)
            rm.update(gene_MSE=((retr_np@decoder.T-matched)**2).mean(1), gene_correlation=corr(retr_np@decoder.T, matched))
            metrics = {'direct_'+k: v for k, v in direct_metrics.items()} | {'retrieval_'+k: v for k, v in rm.items()}
            teacher_report[variant]['evaluations'][name] = aggregate(metrics, groups)
            for j, pert in enumerate(perts):
                fit_rows.append({'variant': variant, 'input': name, 'perturbation': pert, 'cells': int(counts[j]),
                                 **{k: float(v[j]) for k, v in metrics.items()}})
        print('TEACHER', variant, json.dumps(teacher_report[variant]['evaluations']['native']), flush=True)
        # Disjoint within-FIT halves. Each model sees exactly the same eligible cells.
        for repeat, halves in enumerate(plans):
            for regime in ('native_budget', 'common192'):
                outputs = []
                for direction in range(2):
                    cap = regime == 'common192' or variant == 'baseline'
                    lists = [v[:192] if cap else v for v in halves[direction]]
                    keys, z = run_lists(model, identity, lists, affected_rows, cells['residual64'], normal_mean, normal_std)
                    opposite = np.stack([cells['coefficients210'][v].mean(0) for v in halves[1-direction]])
                    raw_pred = z*std+mean
                    dm = errors(raw_pred, opposite, std)
                    retr, _ = retrieve(torch.as_tensor(keys, device='cuda'), native_tensor, memory, torch.as_tensor(affected_rows, device='cuda'))
                    rm = errors(retr.cpu().numpy(), opposite, std)
                    naive = np.stack([cells['coefficients210'][v].mean(0) for v in lists])
                    nm = errors(naive, opposite, std)
                    for j, row in enumerate(affected_rows):
                        split_rows.append({'variant': variant, 'regime': regime, 'repeat': repeat, 'direction': direction,
                                           'perturbation': perts[row], 'query_cells': len(lists[j]), 'target_cells': len(halves[1-direction][j]),
                                           **{'direct_'+k: float(v[j]) for k, v in dm.items()},
                                           **{'retrieval_'+k: float(v[j]) for k, v in rm.items()},
                                           **{'cell_mean_'+k: float(v[j]) for k, v in nm.items()}})
                    outputs.append((keys, raw_pred))
                stability = cosine(outputs[0][0], outputs[1][0])
                drift = (((outputs[0][1]-outputs[1][1])/std)**2).mean(1)
                for j, row in enumerate(affected_rows):
                    split_stability.append({'variant': variant, 'regime': regime, 'repeat': repeat, 'perturbation': perts[row],
                                            'key_cosine': float(stability[j]), 'prediction_standardized_MSE_between_halves': float(drift[j])})
        print('SPLITS_DONE', variant, flush=True)
        del model, inp, state, common
        gc.collect(); torch.cuda.empty_cache()
        # Native student replay and teacher-query oracle under each student's exact scorer.
        ctx = p.context(root, variant)
        if variant == 'baseline':
            rows = pin['per_seed']
        else:
            rows = [r for r in c.panel.read_json(root/'results.json') if r['variant'] == variant]
        assert sorted(r['seed'] for r in rows) == list(SEEDS)
        student_report[variant] = []
        for row in rows:
            arm = (root/'reference/arms' if variant == 'baseline' else root/'arms')/row['arm']
            student = f.initialize(root/'active', row['seed'])
            student.load_state_dict(torch.load(arm/'model.pt', map_location='cuda', weights_only=True)['state_dict'])
            student.eval(); student.requires_grad_(False)
            receipt['files'][str(arm/'model.pt')] = c.base.sha(arm/'model.pt')
            assert receipt['files'][str(arm/'model.pt')] == row['checkpoint_sha256']
            with torch.no_grad():
                predictions, _ = t.s.predict(student, ctx, .2, 4.)
                maxerr = 0.
                for split in d.SPLITS:
                    saved = c.load(arm/(split+'.npz'))
                    for k, value in saved.items():
                        if np.issubdtype(value.dtype, np.number):
                            maxerr = max(maxerr, float(abs(predictions[split][k]-value).max()))
                        else: np.testing.assert_array_equal(predictions[split][k], value)
                assert maxerr == 0., maxerr
                q, fq, fd = p.h.representations(student, ctx, 'fit')
                # DirectMILStudent emits one normalized query slot.
                if isinstance(q, tuple): q = q[0]
                if q.ndim == 3:
                    assert q.shape[1] == 1; q = q[:, 0]
                q = F.normalize(q, dim=1)
                extra = 4.*(F.normalize(fq, dim=1)@F.normalize(fd, dim=1).T)
                pred, sw = retrieve(q, ctx['keys'], memory, idx, .2, extra)
                np.testing.assert_allclose(pred.cpu().numpy(), predictions['fit']['coefficients'], rtol=0, atol=1e-6)
                oracle, tw = retrieve(ctx['keys'], ctx['keys'], memory, idx, .2, extra)
                metrics = errors(pred.cpu().numpy(), target, std)
                oracle_metrics = errors(oracle.cpu().numpy(), target, std)
                metrics = {'student_'+k: v for k, v in metrics.items()} | {'teacher_query_oracle_'+k: v for k, v in oracle_metrics.items()}
                metrics['alignment_cosine'] = F.cosine_similarity(q, ctx['keys'], dim=1).cpu().numpy()
                metrics['oracle_to_student_donor_KL'] = (tw*(tw.clamp_min(1e-30).log()-sw.clamp_min(1e-30).log())).sum(1).cpu().numpy()
                metrics['donor_total_variation'] = (.5*(tw-sw).abs().sum(1)).cpu().numpy()
                metrics['student_oracle_prediction_MSE'] = ((pred-oracle)**2).mean(1).cpu().numpy()
                result = {'seed': row['seed'], 'prediction_replay_max_error': maxerr, 'HOLD_PD': row['step03_hold_PD'], 'TUNE_PD': row['tune_PD'], 'FIT': aggregate(metrics, groups)}
                student_report[variant].append(result)
                for j, pert in enumerate(perts):
                    student_rows.append({'variant': variant, 'seed': row['seed'], 'perturbation': pert, 'cells': int(counts[j]), **{k: float(v[j]) for k, v in metrics.items()}})
                truth = c.load(root/'active/parent/labels/hold.npz')
                np.testing.assert_array_equal(truth['perts'], predictions['hold']['perts'])
                hc = corr(predictions['hold']['gene_delta'], truth['gene_delta'])
                assert abs(float(hc.mean())-row['step03_hold_PD']) < 1e-8
                hold_corr[(variant, row['seed'])] = hc
                print('STUDENT', variant, row['seed'], json.dumps(result), flush=True)
            del student
        del ctx
        gc.collect(); torch.cuda.empty_cache()
        write(out/'progress.json', {'teachers': teacher_report, 'students': student_report})
    # Per-perturbation deltas average repeated draws before bootstrapping.
    cross_summary = {}
    for regime in ('native_budget', 'common192'):
        cross_summary[regime] = {}
        per_variant = {}
        for variant in VARIANTS:
            selected = [r for r in split_rows if r['variant'] == variant and r['regime'] == regime]
            fields = [k for k in selected[0] if k.startswith(('direct_', 'retrieval_', 'cell_mean_'))]
            pp = {k: np.array([np.mean([r[k] for r in selected if r['perturbation'] == perts[j]]) for j in affected_rows]) for k in fields}
            stab = [r for r in split_stability if r['variant'] == variant and r['regime'] == regime]
            cross_summary[regime][variant] = {k: float(v.mean()) for k, v in pp.items()}
            cross_summary[regime][variant].update(key_cosine_between_halves=float(np.mean([r['key_cosine'] for r in stab])),
                prediction_MSE_between_halves=float(np.mean([r['prediction_standardized_MSE_between_halves'] for r in stab])))
            per_variant[variant] = pp
        for variant in VARIANTS[1:]:
            cross_summary[regime][variant]['paired_vs_baseline'] = {k: paired_ci(per_variant[variant][k]-per_variant['baseline'][k]) for k in ('direct_standardized_coefficient_MSE', 'retrieval_standardized_coefficient_MSE')}
    hold_delta = {v: paired_ci(np.mean([hold_corr[(v, s)]-hold_corr[('baseline', s)] for s in SEEDS], axis=0)) for v in VARIANTS[1:]}
    csv_write(out/'teacher_per_perturbation.csv', fit_rows)
    csv_write(out/'student_per_perturbation.csv', student_rows)
    csv_write(out/'cross_subset_reconstruction.csv', split_rows)
    csv_write(out/'cross_subset_stability.csv', split_stability)
    report = {'teachers': teacher_report, 'students': student_report, 'cross_subset': cross_summary, 'HOLD_paired_uncertainty': hold_delta,
              'elapsed_seconds': time.monotonic()-started, 'no_parameter_fitting': True}
    write(out/'diagnostics.json', report)
    write(out/'runner_verification.json', {'verified': True, 'student_models_replayed': 9,
        'maximum_student_prediction_error': max(r['prediction_replay_max_error'] for rows in student_report.values() for r in rows),
        'maximum_teacher_key_error': max(r['key_replay_max_error'] for r in teacher_report.values()),
        'same_response_targets_and_identity_hashes': True, 'all_self_donor_weights_zero': True,
        'no_parameter_updates': True, 'cross_subset_is_within_training_population': True})
    receipt['output_hashes'] = {q.name: c.base.sha(q) for q in out.iterdir() if q.is_file()}
    write(out/'receipt.json', receipt)
    print('DIAGNOSTICS_COMPLETE', report['elapsed_seconds'], json.dumps(hold_delta), flush=True)


if __name__ == '__main__':
    main()
