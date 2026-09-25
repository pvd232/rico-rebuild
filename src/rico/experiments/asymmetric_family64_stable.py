"""Opt-in normalization repair for the asymmetric Family64 cross-fit experiment.

No production defaults are changed. The only new policy is a source standard-
deviation floor of 1% of the support-only block RMS standard deviation (absolute
minimum 1e-6). It applies to full-FIT inference and fold-specific training alike.
Response coordinates, output scaling, control/shift, encoder, loss and budgets
remain fixed. This is partial cross-fitting, not full pipeline independence.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from rico.experiments import asymmetric_family64_oof as base

SOURCE = base.EXP / 'asymmetric_family64_oof/36084977206'
RELATIVE_STD_FLOOR = 0.01
ABSOLUTE_STD_FLOOR = 1e-6
ARMS = ('fold_bank_control', 'fold_oof_family')
SOURCE_SUMMARY_SHA = '1f8221683ab438f2bb5f1e5fc79b8c5f9c739ddacf5a0e69d5c80f5a5e3f4766'


def code_receipt() -> dict:
    return {**base.code_receipt(), str(Path(__file__)): base.sha(Path(__file__))}


def precise_math() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def stable_augment(support: np.ndarray, query: np.ndarray, widths: dict) -> tuple[dict, dict]:
    """Fit every statistic on support only; never clip or remove query rows."""
    if support.ndim != 2 or query.ndim != 2 or support.shape[1] != query.shape[1]:
        raise ValueError('incompatible source matrices')
    if len(support) < 2 or sum(widths.values()) != support.shape[1]:
        raise ValueError('invalid support or block widths')
    if not np.isfinite(support).all() or not np.isfinite(query).all():
        raise ValueError('nonfinite raw priors')
    # Preserve legacy means/std arithmetic on ordinary columns. Only denominators
    # change. Block RMS uses float64 accumulation to avoid underflow.
    mean = support.mean(0, keepdims=True)
    std = support.std(0, keepdims=True)
    scale = std.copy()
    blocks = []
    cursor = 0
    for name, width in widths.items():
        end = cursor + width
        local = std[0, cursor:end]
        rms = float(np.sqrt(np.mean(local.astype(np.float64) ** 2)))
        floor = max(ABSOLUTE_STD_FLOOR, RELATIVE_STD_FLOOR * rms)
        # A completely constant block carries no fitted signal.
        if rms == 0:
            floor = 1.0
        scale[0, cursor:end] = np.maximum(local, floor)
        blocks.append(dict(name=name, width=width, support_rms_std=rms,
                           std_floor=floor, floored_columns=int(np.sum(local < floor)),
                           nonzero_floored_columns=int(np.sum((local > 0) & (local < floor)))))
        cursor = end
    augmented = {}
    for name, values in [('fit', support), ('query', query)]:
        z = ((values - mean) / scale).astype(np.float32)
        if not np.isfinite(z).all():
            raise ValueError('nonfinite normalized prior')
        augmented[name] = np.concatenate((z, np.ones((len(z), 1), dtype=np.float32)), 1)
    return augmented, dict(mean=mean, std=std, scale=scale, blocks=blocks)


def unit_checks() -> dict:
    rng = np.random.default_rng(651)
    x = rng.normal(size=(100, 4)).astype(np.float32)
    x[:, 1] *= 1e-6
    x[:, 2] = 0
    q = x[:3].copy(); q[0, 1] = .15
    a, s = stable_augment(x, q, {'test': 4})
    changed = q * 1000
    _, t = stable_augment(x, changed, {'test': 4})
    for key in ('mean', 'std', 'scale'):
        np.testing.assert_array_equal(s[key], t[key])
    legacy = base._standardize_family64_sources({'fit': x, 'query': q})
    np.testing.assert_array_equal(a['fit'][:, [0, 3]], legacy['fit'][:, [0, 3]])
    assert float(abs(a['query'][0, 1])) < 100
    zero, _ = stable_augment(np.zeros((4, 2), np.float32), np.ones((1, 2), np.float32), {'zero': 2})
    assert np.isfinite(zero['query']).all()
    assert np.count_nonzero(zero['fit'][:, :2]) == 0
    return dict(query_independent_statistics=True, unchanged_ordinary_columns=True,
                constant_columns_finite=True, tiny_variance_query_abs=float(abs(a['query'][0, 1])))


def stable_fit(raw: np.ndarray, target: np.ndarray, support: np.ndarray,
               query: np.ndarray, widths: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    augmented, stats = stable_augment(raw[support], query, widths)
    prediction = base._grouped_ridge_predictions(augmented, {'fit': target[support]}, widths, base.ridge_config())
    return prediction['fit'], prediction['query'], stats


def check_source(data: dict) -> dict:
    base.check_prepared(SOURCE, data)
    if base.sha(SOURCE / 'summary.json') != SOURCE_SUMMARY_SHA:
        raise RuntimeError('source summary changed')
    receipt = json.loads((SOURCE / 'resolved_artifact_spec.json').read_text())
    verified = json.loads((SOURCE / 'verified_receipt.json').read_text())
    if verified['status'] != 'verified' or receipt['code'] != base.code_receipt():
        raise RuntimeError('source experiment not verified or code changed')
    if receipt['inputs'] != data['manifest']:
        raise RuntimeError('source input drift')
    for rel, expected in receipt['outputs'].items():
        if base.sha(SOURCE / rel) != expected:
            raise RuntimeError('source output drift: ' + rel)
    return dict(run_id='36084977206', summary_sha256=SOURCE_SUMMARY_SHA,
                receipt_sha256=base.sha(SOURCE / 'resolved_artifact_spec.json'),
                source_outputs_checked=len(receipt['outputs']))


def prepare(data: dict, out: Path) -> dict:
    precise_math()
    raw, tune_raw, widths = base.source_matrix(data)
    with np.load(SOURCE / 'fold_family64.npz', allow_pickle=False) as z:
        target = z['target64'].copy(); folds = z['folds'].copy(); legacy = z['family'].copy()
        np.testing.assert_array_equal(z['ids'], data['ids'])
    target_check = base._direct_svd64_coefficient_targets({'fit': data['coefficient']}, 64,
                                                         whiten=True, refit_scope='fit_only')['fit']
    np.testing.assert_array_equal(target, target_check)
    all_rows = np.arange(len(raw))
    # Replay actual legacy construction before measuring the repair.
    lf, lt = base.fit_family(raw, target, all_rows, tune_raw, widths)
    np.testing.assert_array_equal(lf, data['family_fit'])
    np.testing.assert_array_equal(lt, data['family_tune'])
    full, tune, fs = stable_fit(raw, target, all_rows, tune_raw, widths)
    scaled_full = base.scale_family(full, full)
    scaled_tune = base.scale_family(full, tune)
    np.savez_compressed(out / 'inference_family64.npz', fit=scaled_full, tune=scaled_tune,
                        raw_fit=full, raw_tune=tune, fit_ids=data['ids'], tune_ids=data['tune_ids'])
    np.savez_compressed(out / 'normalizer_full.npz', **{k: fs[k] for k in ('mean', 'std', 'scale')})
    matrices = []; diagnostics = []
    watched = int(np.flatnonzero(data['ids'] == 'HGNC:4983')[0])
    watched_column = widths['gene_family'] + widths['ppi_spectral'] + 68
    for fold in range(5):
        support = np.flatnonzero(folds != fold); hidden = np.flatnonzero(folds == fold)
        sp, p, stats = stable_fit(raw, target, support, raw, widths)
        family = base.scale_family(sp, p)
        poisoned = target.copy(); poisoned[hidden] += 10000
        pp, pq, _ = stable_fit(raw, poisoned, support, raw, widths)
        np.testing.assert_array_equal(p, pq)
        np.testing.assert_array_equal(family, base.scale_family(pp, pq))
        np.savez_compressed(out / f'normalizer_fold_{fold}.npz',
                            **{k: stats[k] for k in ('mean', 'std', 'scale')}, support=support, query=hidden)
        matrices.append(family)
        row = dict(fold=fold, support_count=len(support), query_count=len(hidden),
                   old_query_absmax=float(np.max(np.abs(legacy[fold, hidden]))),
                   new_query_absmax=float(np.max(np.abs(family[hidden]))),
                   new_query_abs_quantiles=np.quantile(np.abs(family[hidden]), [.5, .99, .999, 1]).tolist(),
                   poison_max_abs=0.0, normalizer=stats['blocks'])
        if watched in hidden:
            row['HMGB1'] = dict(old_family_absmax=float(np.abs(legacy[fold, watched]).max()),
                new_family_absmax=float(np.abs(family[watched]).max()),
                support_std=float(stats['std'][0, watched_column]),
                stable_scale=float(stats['scale'][0, watched_column]),
                raw_query=float(raw[watched, watched_column]),
                stabilized_source=float((raw[watched, watched_column] - stats['mean'][0, watched_column]) / stats['scale'][0, watched_column]))
            if row['HMGB1']['new_family_absmax'] >= row['HMGB1']['old_family_absmax'] / 100:
                raise RuntimeError('known normalization outlier was not stabilized by at least 100x')
        diagnostics.append(row); base.log('STABLE_FOLD', row)
    np.savez_compressed(out / 'fold_family64.npz', family=np.stack(matrices), folds=folds,
                        target64=target, ids=data['ids'])
    poisoned = target.copy(); poisoned[folds == 0] += 10000
    _, changed, _ = stable_fit(raw, poisoned, all_rows, tune_raw, widths)
    positive = float(np.max(np.abs(changed - tune)))
    if positive < 1:
        raise RuntimeError('positive label-poison control failed')
    checks = dict(legacy_family_reconstruction_exact=True, folds=diagnostics,
                  full_normalizer=fs['blocks'], positive_poison_max_abs=positive,
                  full_fit_family_delta_rmse=float(np.sqrt(np.mean((scaled_full-data['fit'][:, 128:]).astype(float)**2))),
                  tune_family_delta_rmse=float(np.sqrt(np.mean((scaled_tune-data['tune'][:, 128:]).astype(float)**2))),
                  hold_response_arrays_decoded=0)
    base.save_json(out / 'preparation_checks.json', checks)
    return checks


def stable_data(data: dict, out: Path) -> dict:
    d = {**data, 'fit': data['fit'].copy(), 'tune': data['tune'].copy()}
    with np.load(out / 'inference_family64.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['fit_ids'], data['ids'])
        np.testing.assert_array_equal(z['tune_ids'], data['tune_ids'])
        d['fit'][:, 128:] = z['fit']; d['tune'][:, 128:] = z['tune']
    np.testing.assert_array_equal(d['fit'][:, :128], data['fit'][:, :128])
    np.testing.assert_array_equal(d['tune'][:, :128], data['tune'][:, :128])
    return d


def replay(folder: Path, data: dict, d: dict, arms: tuple) -> list:
    replays = []
    for seed in base.SEEDS:
        base.configure_reproducible_torch(seed, torch.device('cuda'), fast_cuda=True)
        for arm in arms:
            p = torch.load(folder / str(seed) / (arm+'.pt'), map_location='cpu', weights_only=False)
            model = base.HopfieldEncoder(192, 384, 128).cuda()
            model.load_state_dict(p['state_dict'])
            v = base.score(model, d, p['best']).cpu().numpy()
            f = base.score(model, d, data['source_config']['retrieval_selection']).cpu().numpy()
            with np.load(folder / str(seed) / (arm+'_scores.npz'), allow_pickle=False) as z:
                np.testing.assert_allclose(v, z['scores'], rtol=0, atol=1e-7)
                np.testing.assert_allclose(f, z['fixed_inference_scores'], rtol=0, atol=1e-7)
                np.testing.assert_array_equal(z['perts_tune'], data['tune_axis'])
            r = json.loads((folder / str(seed) / (arm+'.json')).read_text())
            if base.state_sha(p['state_dict']) != r['selected_state_sha256']:
                raise RuntimeError('checkpoint tensor hash mismatch')
            replays.append(dict(seed=seed, arm=arm, tune=float(v.mean()), epoch=p['best']['epoch']))
    return replays


def summarize(out: Path, rows: list) -> dict:
    aggregates = []; vectors = {}; fixed = {}
    groups = [('legacy_'+a, SOURCE, a) for a in base.ARMS] + [('stable_'+a, out, a) for a in ARMS]
    for name, folder, arm in groups:
        rr = [json.loads((folder / str(seed) / (arm+'.json')).read_text()) for seed in base.SEEDS]
        vs = []; fx = []
        for seed in base.SEEDS:
            with np.load(folder / str(seed) / (arm+'_scores.npz'), allow_pickle=False) as z:
                vs.append(z['scores'].astype(float)); fx.append(z['fixed_inference_scores'].astype(float))
        vectors[name] = np.stack(vs); fixed[name] = np.stack(fx)
        scores = [r['best']['tune_pd'] for r in rr]
        aggregates.append(dict(arm=name, canonical=scores[0], mean=float(np.mean(scores)),
            per_seed=scores, epochs=[r['best']['epoch'] for r in rr],
            policies=[r['best'] for r in rr]))
    idx = np.random.default_rng(718).integers(0, 357, (10000, 357))
    pairs = [('stable_fold_oof_family', 'legacy_fold_oof_family'),
             ('stable_fold_bank_control', 'legacy_fold_bank_control'),
             ('stable_fold_oof_family', 'stable_fold_bank_control'),
             ('stable_fold_oof_family', 'legacy_historical')]
    contrasts = []
    for a, b in pairs:
        delta = vectors[a] - vectors[b]; m = delta.mean(0)
        contrasts.append(dict(candidate=a, reference=b, mean_delta=float(m.mean()),
            per_seed_delta=delta.mean(1).tolist(), conditional_95pct=np.quantile(m[idx].mean(1), [.025, .975]).tolist(),
            fixed_inference_delta=float((fixed[a]-fixed[b]).mean())))
    return dict(aggregate=aggregates, contrasts=contrasts, new_training_runs=len(rows),
        hold_evaluated=False, promoted=False,
        qualification='Fixed one-percent source scale floor, not a tuned threshold. TUNE-selected comparisons only; shared full-FIT response geometry remains frozen.')


def run(out: Path) -> None:
    started = time.time(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'experiment_spec.json').exists():
        raise FileExistsError('refusing to overwrite a run')
    data = base.load_inputs(); source = check_source(data)
    plan = dict(study='asymmetric_family64_stable', code=code_receipt(), inputs=data['manifest'], source=source,
        policy='scale_j = max(std_support_j, 0.01 * RMS(std_support_in_same_block), 1e-6); all-constant block scale=1',
        floor_type='standard deviation; variance floor is 0.0001 times block mean variance',
        policy_selection='one engineering choice fixed before training; no threshold sweep or HMGB1-specific exception',
        normalization_scope='support-only statistics in folds; FIT-only at inference; no TUNE or HOLD prior statistics',
        stable_arms=ARMS, reused_legacy_arms=base.ARMS, seeds=base.SEEDS, updates=90,
        architecture='shared encoder Q=[0,0,F], K=[0,Robs,F]', loss='unchanged donor KL',
        output_scaling='unchanged', predicted_gene_shift='unchanged FIT-only predictor, penalty 0.1',
        fold_assignment='reuse exact prior five folds', inference_search='unchanged original grid',
        limitation='Partial cross-fitting conditional on frozen full-FIT response geometry.',
        hold_evaluation=False, promotion=False, run_id=os.environ.get('GITHUB_RUN_ID'), commit=os.environ.get('GITHUB_SHA'))
    base.save_json(out / 'experiment_spec.json', plan)
    tests = unit_checks(); base.save_json(out / 'unit_checks.json', tests)
    base.log('STABLE_PLAN', {k:plan[k] for k in ('policy','stable_arms','seeds','hold_evaluation')})
    prepare(data, out)
    old_d = base.tensors(data, SOURCE)
    old_replays = replay(SOURCE, data, old_d, base.ARMS)
    base.save_json(out / 'legacy_replay.json', old_replays)
    sd = stable_data(data, out); d = base.tensors(sd, out)
    rows = []
    for seed in base.SEEDS:
        for arm in ARMS:
            row = base.train_arm(sd, d, out, seed, arm)
            ref = json.loads((SOURCE / str(seed) / (arm+'.json')).read_text())
            if row['initial_state_sha256'] != ref['initial_state_sha256'] or row['fold_assignment_sha256'] != ref['fold_assignment_sha256']:
                raise RuntimeError('matched initialization or folds changed')
            rows.append(row)
        base.save_json(out / 'partial_results.json', rows)
    summary = summarize(out, rows); summary['elapsed_seconds'] = time.time()-started
    base.save_json(out / 'summary.json', summary)
    outputs = {str(p.relative_to(out)):base.sha(p) for p in out.rglob('*') if p.is_file() and p.suffix!='.log'}
    base.save_json(out / 'resolved_artifact_spec.json', dict(status='trained', code=code_receipt(),
        inputs=data['manifest'], source=source, outputs=outputs, python=platform.python_version(),
        torch=torch.__version__, device=torch.cuda.get_device_name(0), run_id=os.environ.get('GITHUB_RUN_ID')))
    base.log('STABLE_SUMMARY', summary)


def verify(out: Path) -> None:
    receipt = json.loads((out / 'resolved_artifact_spec.json').read_text())
    data = base.load_inputs(); check_source(data)
    if receipt['code'] != code_receipt() or receipt['inputs'] != data['manifest']:
        raise RuntimeError('input or code drift')
    for rel, expected in receipt['outputs'].items():
        if base.sha(out / rel) != expected:
            raise RuntimeError('output drift: '+rel)
    precise_math(); unit_checks()
    raw, tune_raw, widths = base.source_matrix(data)
    with np.load(out / 'fold_family64.npz', allow_pickle=False) as z:
        target = z['target64'].copy(); folds = z['folds'].copy(); families = z['family'].copy()
    for fold in range(5):
        support = np.flatnonzero(folds != fold)
        sp, p, stats = stable_fit(raw, target, support, raw, widths)
        np.testing.assert_allclose(base.scale_family(sp, p), families[fold], rtol=0, atol=1e-6)
        with np.load(out / f'normalizer_fold_{fold}.npz', allow_pickle=False) as z:
            for key in ('mean', 'std', 'scale'):
                np.testing.assert_array_equal(z[key], stats[key])
    sp, p, _ = stable_fit(raw, target, np.arange(len(raw)), tune_raw, widths)
    with np.load(out / 'inference_family64.npz', allow_pickle=False) as z:
        np.testing.assert_allclose(base.scale_family(sp,sp), z['fit'], rtol=0, atol=1e-6)
        np.testing.assert_allclose(base.scale_family(sp,p), z['tune'], rtol=0, atol=1e-6)
    legacy = replay(SOURCE, data, base.tensors(data, SOURCE), base.ARMS)
    sd = stable_data(data,out)
    stable = replay(out, sd, base.tensors(sd,out), ARMS)
    final = dict(status='verified', source_run='36084977206', run_id=os.environ.get('GITHUB_RUN_ID'),
        inputs_checked=len(receipt['inputs']), outputs_checked=len(receipt['outputs']),
        rebuilt_ridges=6, checkpoint_replays=len(legacy)+len(stable), stable_replays=stable,
        hold_response_arrays_decoded=0, promoted=False, summary_sha256=base.sha(out/'summary.json'))
    base.save_json(out / 'verified_receipt.json', final); base.log('STABLE_VERIFIED', final)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('run','verify'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    {'run':run,'verify':verify}[args.phase](args.output)


if __name__ == '__main__':
    main()
