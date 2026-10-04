"""Frozen-checkpoint context diagnostics; no training or model selection."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import numpy as np
import torch
from rico.experiments.archive import direct_mil_sparse_hetero_panel as frozen
from rico.experiments.archive import direct_mil_context_diagnostics_core as core

PINS = {frozen.architecture: '0b03b92cbc7760329e96645ef423311b4d2197c836374fedd1169c4b50edd007',
        frozen: '5821c20cec7d87406af98eb747b5004a611102fb4bbc56be105eaae74a000f46',
        frozen.control: '356be4720c87894b39bf1ad12e822bdd068cf961dee63561f8e5ccafe1e142b8'}
ARMS, SEEDS, SPLITS = frozen.ARMS, frozen.SEEDS, frozen.SPLITS
VARIANTS = ('baseline', 'fit_mean', 'shuffle0', 'shuffle1', 'shuffle2', 'zero')
EXP, sha = frozen.base.EXP, frozen.base.sha
CANDIDATE_PINS = {'manifest.json': '9adc83ffbe8a43fba540494addc444959f019c6d62c8fd6cca34458e9f09bc3c',
                  'tune_freeze.json': '0ceaff79cec2fd20504b20c07507b62f3eb23bd222cff8095901b32d490f14c4'}


def numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def plain(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def write(path, value):
    path.write_text(json.dumps(plain(value), indent=2, sort_keys=True, allow_nan=False) + '\n')


def policy():
    return {'new_student_fits': 0, 'checkpoint_source': 'sparse_hetero_panel/36174478400-1',
            'arms': list(ARMS), 'seeds': list(SEEDS), 'checkpoint_epoch': 8,
            'variants_all_models': list(VARIANTS), 'MC_draws': 16,
            'MC_models': 'six sparse checkpoints plus dense canonical zero-noise control; fixed encoded graph, selector randomness only',
            'gradient_models': 'all six sparse models plus dense canonical seed123460',
            'gradient_scope': 'weighted loss terms on a fixed FIT minibatch; exact indices and RNG seeds recorded by core',
            'heavy_dense_seed': SEEDS[0], 'selection': 'none; diagnostic interventions are not model candidates',
            'HOLD_access': 'only after all TUNE diagnostics and this policy are saved and hashed',
            'HOLD_status': 'previously observed development split; descriptive intervention effects',
            'baseline_replay': 'all stored FIT/TUNE/HOLD prediction fields, exact equality; original NumPy baseline decode at artifact boundary',
            'production_promotion': False}


@contextmanager
def reject_hold_labels():
    original = np.lib.npyio.NpzFile.__getitem__
    def guarded(instance, key):
        if 'hold' in str(key).lower() and any(x in str(key).lower() for x in ('global_delta', 'matched_delta', 'coefficient_target', 'truth')):
            raise RuntimeError('HOLD labels opened before diagnostic freeze: ' + str(key))
        return original(instance, key)
    np.lib.npyio.NpzFile.__getitem__ = guarded
    try:
        yield
    finally:
        np.lib.npyio.NpzFile.__getitem__ = original


def setup(args):
    if platform.node() != 'mantra-rico-l4-regular-2':
        raise RuntimeError('Use the dedicated named L4')
    for module, expected in PINS.items():
        if sha(Path(module.__file__)) != expected:
            raise RuntimeError('Frozen source changed: ' + module.__name__)
    data = frozen.prepare(args)
    manifest_path, freeze_path = args.candidate / 'manifest.json', args.candidate / 'tune_freeze.json'
    for name, expected in CANDIDATE_PINS.items():
        if sha(args.candidate / name) != expected:
            raise RuntimeError('Trusted candidate receipt differs: ' + name)
    manifest = frozen.panel.read_json(manifest_path)
    for path, digest in data['hashes'].items():
        if manifest['files_sha256'].get(path) != digest:
            raise RuntimeError('Candidate source/input DAG mismatch: ' + path)
    def checked(path):
        if manifest['outputs_sha256'].get(str(path)) != sha(path):
            raise RuntimeError('Candidate output missing or changed: ' + str(path))
        data['hashes'][str(path)] = sha(path)
    checked(freeze_path)
    selection = frozen.panel.read_json(freeze_path)
    if set(selection['epochs']) != set(ARMS) or any(int(e) != 8 for e in selection['epochs'].values()):
        raise RuntimeError('Expected the frozen epoch8 checkpoints for all three arms')
    for arm in ARMS:
        for seed in SEEDS:
            folder = args.candidate / 'runs' / arm / str(seed) / '8'
            for name in ('model.pt', 'fit.npz', 'tune.npz', 'hold.npz'):
                checked(folder / name)
    with np.load(args.stack / 'response_target_bundle.npz', allow_pickle=False) as z:
        genes = z['response_gene_ids'].astype(str)
    with np.load(data['scoring'], allow_pickle=False) as z:
        np.testing.assert_array_equal(genes, z['response_gene_ids'].astype(str))
    for path in (manifest_path, Path(__file__), Path(core.__file__)):
        data['hashes'][str(path)] = sha(path)
    data['gene_ids'] = genes
    return data, selection


def load_model(args, data, arm, seed):
    model = frozen.initialize(seed, data)
    path = args.candidate / 'runs' / arm / str(seed) / '8/model.pt'
    checkpoint = torch.load(path, map_location=data['device'], weights_only=False)
    if (checkpoint['arm'], checkpoint['seed'], checkpoint['epoch']) != (arm, seed, 8):
        raise RuntimeError('Checkpoint identity differs')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.eval()


def baseline_arrays(outputs, data, args, arm, seed):
    """CPU conversion once; reproduce the historical baseline decoding order."""
    result, errors = {}, {}
    for split in SPLITS:
        actual = {k: numpy(v) for k, v in outputs[split].items()}
        if split != 'fit':
            actual['gene_delta'] = np.asarray(actual['coefficients'] @ data['decoder'].T + data['shifts'][split], np.float32)
        source = args.candidate / 'runs' / arm / str(seed) / '8' / (split + '.npz')
        with np.load(source, allow_pickle=False) as saved:
            if set(saved.files) != set(actual):
                raise RuntimeError('Baseline field coverage differs: ' + split)
            for field in saved.files:
                np.testing.assert_array_equal(actual[field], saved[field], err_msg=f'{arm}/{seed}/{split}/{field}')
                if field != 'perts':
                    errors[split + '/' + field] = float(np.max(np.abs(actual[field] - saved[field])))
        result[split] = actual
    return result, errors


def rows(prediction, truth, device):
    a, b = (torch.as_tensor(x, dtype=torch.float64, device=device) for x in (prediction, truth))
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-8)).cpu().numpy()


def score_files(args, data, split, truth):
    result, scores = {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            key = arm + '/' + str(seed)
            result[key], scores[key] = {}, {}
            for path in sorted((args.out / 'runs' / arm / str(seed)).glob('*_' + split + '.npz')):
                variant = path.name[:-(len(split) + 5)]
                with np.load(path, allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['perts'].astype(str), data['perts'][split])
                    value = rows(z['gene_delta'], truth, data['device'])
                scores[key][variant] = value
                result[key][variant] = {'PearsonDelta': float(value.mean()), 'row_count': len(value)}
            baseline = scores[key]['baseline']
            for variant, value in scores[key].items():
                delta = value - baseline
                result[key][variant].update(delta_vs_baseline=float(delta.mean()),
                                           delta_quantiles=np.quantile(delta, [0, .25, .5, .75, 1]).tolist())
    np.savez_compressed(args.out / (split + '_row_scores.npz'), perts=data['perts'][split],
                        **{k.replace('/', '_') + '__' + v: x for k, values in scores.items() for v, x in values.items()})
    return result


def run(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise RuntimeError('Fresh output directory required')
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / 'diagnostic_policy.json', policy())
    write(args.out / 'self_test.json', core.self_test())
    reports, replay = {}, {}
    with reject_hold_labels():
        data, selection = setup(args)
        for arm in ARMS:
            for seed in SEEDS:
                folder = args.out / 'runs' / arm / str(seed)
                folder.mkdir(parents=True)
                model = load_model(args, data, arm, seed)
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                heavy = arm != 'dense' or seed == SEEDS[0]
                output, report = core.diagnose(model, arm, data, seed, heavy=heavy)
                if any(not torch.equal(v, model.state_dict()[k]) for k, v in state.items()):
                    raise RuntimeError('Diagnostic mutated model state')
                expected = set(VARIANTS) | ({'mc_mean'} if heavy else set())
                if set(output) != expected:
                    raise RuntimeError('Diagnostic variant coverage differs')
                output['baseline'], errors = baseline_arrays(output['baseline'], data, args, arm, seed)
                replay[arm + '/' + str(seed)] = errors
                for variant, split_outputs in output.items():
                    for split in SPLITS:
                        value = {k: numpy(v) for k, v in split_outputs[split].items()
                                 if k in ('perts', 'coefficients', 'gene_delta') or variant == 'baseline'}
                        np.testing.assert_array_equal(value['perts'].astype(str), data['perts'][split])
                        if not all(np.isfinite(v).all() for k, v in value.items() if k != 'perts'):
                            raise RuntimeError('Nonfinite diagnostic prediction')
                        np.savez_compressed(folder / (variant + '_' + split + '.npz'), **value)
                samples = report.pop('_mc_coefficients', None)
                if samples is not None:
                    np.savez_compressed(folder / 'mc_draws.npz',
                        **{s + '_coefficients': numpy(samples[:, data['indices'][s]]) for s in ('tune', 'hold')},
                        **{s + '_perts': data['perts'][s] for s in ('tune', 'hold')})
                reports[arm + '/' + str(seed)] = plain(report)
                write(folder / 'mechanism_report.json', report)
                print('CONTEXT_DIAGNOSED', arm, seed, flush=True)
                del model, state, output, report, samples
        tune = score_files(args, data, 'tune', data['truth_tune'])
        for arm in ARMS:
            actual = np.mean([tune[arm + '/' + str(s)]['baseline']['PearsonDelta'] for s in SEEDS])
            if abs(actual - selection['mean_TUNE'][arm]) > 1e-9:
                raise RuntimeError('Baseline TUNE does not reproduce frozen selection')
        write(args.out / 'tune_diagnostics.json', tune)
        write(args.out / 'tune_diagnostic_freeze.json', {'policy_sha256': sha(args.out / 'diagnostic_policy.json'),
            'TUNE_diagnostics_sha256': sha(args.out / 'tune_diagnostics.json'), 'new_selection': False,
            'HOLD_truth_opened': False, 'all_models_diagnosed': len(reports)})
    with np.load(data['scoring'], allow_pickle=False) as z:
        hold_truth = np.asarray(z['global_delta_hold'], np.float32)
        np.testing.assert_array_equal(z['perts_hold'].astype(str), data['perts']['hold'])
    hold = score_files(args, data, 'hold', hold_truth)
    summary = {'new_student_fits': 0, 'selection': 'none', 'policy': policy(), 'TUNE': tune, 'HOLD': hold,
               'mechanisms': reports, 'baseline_exact_replay_errors': replay, 'production_promotion': False}
    write(args.out / 'summary.json', summary)
    write(args.out / 'manifest.json', {'files_sha256': data['hashes'],
          'outputs_sha256': {str(p): sha(p) for p in args.out.rglob('*') if p.is_file()},
          'github_sha': os.environ.get('GITHUB_SHA'), 'run_id': os.environ.get('GITHUB_RUN_ID'),
          'host': platform.node(), 'gpu': torch.cuda.get_device_name()})
    print('CONTEXT_DIAGNOSTICS_COMPLETE', len(reports), flush=True)


def verify(args):
    manifest = frozen.panel.read_json(args.out / 'manifest.json')
    for path, expected in {**manifest['files_sha256'], **manifest['outputs_sha256']}.items():
        if sha(Path(path)) != expected:
            raise RuntimeError('Diagnostic hash mismatch: ' + path)
    if frozen.panel.read_json(args.out / 'diagnostic_policy.json') != policy():
        raise RuntimeError('Policy changed')
    receipt = frozen.panel.read_json(args.out / 'tune_diagnostic_freeze.json')
    if receipt['HOLD_truth_opened'] or receipt['policy_sha256'] != sha(args.out / 'diagnostic_policy.json') or receipt['TUNE_diagnostics_sha256'] != sha(args.out / 'tune_diagnostics.json'):
        raise RuntimeError('TUNE-before-HOLD freeze receipt invalid')
    with reject_hold_labels():
        data, _ = setup(args)
        replay = {}
        for arm in ARMS:
            for seed in SEEDS:
                model = load_model(args, data, arm, seed)
                variants, _ = core.diagnose(model, arm, data, seed, heavy=False)
                variants['baseline'], errors = baseline_arrays(variants['baseline'], data, args, arm, seed)
                replay[arm + '/' + str(seed)] = errors
                for variant in VARIANTS:
                    for split in SPLITS:
                        path = args.out / 'runs' / arm / str(seed) / (variant + '_' + split + '.npz')
                        with np.load(path, allow_pickle=False) as saved:
                            for field in saved.files:
                                np.testing.assert_array_equal(saved[field], numpy(variants[variant][split][field]),
                                                              err_msg=f'Intervention replay: {arm}/{seed}/{variant}/{split}/{field}')
                del model, variants
    with np.load(data['scoring'], allow_pickle=False) as z:
        truth = {'tune': data['truth_tune'], 'hold': np.asarray(z['global_delta_hold'], np.float32)}
    summary = frozen.panel.read_json(args.out / 'summary.json')
    maximum_metric_error, maximum_decode_error, files = 0., 0., 0
    for path in sorted((args.out / 'runs').glob('*/*/*_*.npz')):
        split = path.stem.rsplit('_', 1)[-1]
        if split not in SPLITS:
            continue
        arm, seed = path.parents[1].name, path.parent.name
        variant = path.stem[:-(len(split) + 1)]
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['perts'].astype(str), data['perts'][split])
            if not all(np.isfinite(z[k]).all() for k in z.files if k != 'perts'):
                raise RuntimeError('Nonfinite stored prediction')
            if variant == 'baseline':
                with np.load(args.candidate / 'runs' / arm / seed / '8' / (split + '.npz'), allow_pickle=False) as original:
                    for field in original.files:
                        np.testing.assert_array_equal(z[field], original[field])
            if split != 'fit':
                coef = torch.as_tensor(z['coefficients'], device=data['device'])
                decoded = coef @ data['decoder_t'].T + torch.as_tensor(data['shifts'][split], device=data['device'])
                error = float((decoded - torch.as_tensor(z['gene_delta'], device=data['device'])).abs().max())
                maximum_decode_error = max(maximum_decode_error, error)
                pd = float(rows(z['gene_delta'], truth[split], data['device']).mean())
                expected = summary[split.upper()][arm + '/' + seed][variant]['PearsonDelta']
                maximum_metric_error = max(maximum_metric_error, abs(pd - expected))
        files += 1
    if maximum_decode_error > 1e-5 or maximum_metric_error > 1e-10 or files != (len(VARIANTS) * 9 + 7) * 3:
        raise RuntimeError('Saved numeric checks/variant coverage failed')
    mc_checks = {}
    decoder_gram = data['decoder_t'].double().T @ data['decoder_t'].double() / len(data['decoder'])
    for path in sorted((args.out / 'runs').glob('*/*/mc_draws.npz')):
        arm, seed = path.parents[1].name, path.parent.name
        key = arm + '/' + seed
        mc_checks[key] = {}
        with np.load(path, allow_pickle=False) as saved:
            for split in ('tune', 'hold'):
                np.testing.assert_array_equal(saved[split + '_perts'].astype(str), data['perts'][split])
                draws = torch.as_tensor(saved[split + '_coefficients'], device=data['device'], dtype=torch.float64)
                if draws.shape != (16, len(data['perts'][split]), data['memory'].shape[1]) or not torch.isfinite(draws).all():
                    raise RuntimeError('Invalid saved MC draws')
                with np.load(path.parent / ('mc_mean_' + split + '.npz'), allow_pickle=False) as z:
                    stored_mean = torch.as_tensor(z['coefficients'], device=data['device'], dtype=torch.float64)
                with np.load(path.parent / ('baseline_' + split + '.npz'), allow_pickle=False) as z:
                    baseline = torch.as_tensor(z['coefficients'], device=data['device'], dtype=torch.float64)
                mean = draws.mean(0)
                centered, change, drift = draws - mean, draws - baseline, mean - baseline
                coef_variance = centered.square().mean()
                gene_variance = ((centered @ decoder_gram) * centered).sum(-1).mean()
                gene_drift2 = ((drift @ decoder_gram) * drift).sum(-1).mean()
                coefficient_identity = (change.square().mean() - coef_variance - drift.square().mean()).abs()
                gene_identity = (((change @ decoder_gram) * change).sum(-1).mean() - gene_variance - gene_drift2).abs()
                reported = summary['mechanisms'][key]['conditional_MC']['by_split'][split]
                for value, name in ((coef_variance, 'coefficient_draw_variance_per_coordinate'),
                                    (gene_variance, 'gene_draw_variance_per_coordinate'),
                                    (gene_drift2.sqrt(), 'gene_mean_drift_RMS')):
                    if not np.isclose(float(value), reported[name], rtol=1e-4, atol=1e-8):
                        raise RuntimeError('MC moment replay mismatch: ' + key + '/' + split + '/' + name)
                error = float((mean - stored_mean).abs().max())
                if error > 1e-6 or coefficient_identity > 1e-10 or gene_identity > 1e-10:
                    raise RuntimeError('MC mean/conditional-variance identity failed')
                if arm == 'dense' and not torch.equal(draws, baseline[None].expand_as(draws)):
                    raise RuntimeError('Dense fixed-graph MC control has unexpected randomness')
                mc_checks[key][split] = {'mean_max_error': error, 'coefficient_variance_identity_error': float(coefficient_identity),
                                          'gene_variance_identity_error': float(gene_identity)}
    if len(mc_checks) != 7:
        raise RuntimeError('MC case coverage differs')
    write(args.out / 'runner_verification.json', {'verified': True, 'models': 9, 'new_student_fits': 0,
          'baseline_exact_replay_errors': replay, 'prediction_files_checked': files,
          'maximum_decode_error': maximum_decode_error, 'maximum_metric_error': maximum_metric_error,
          'MC_moment_checks': mc_checks, 'single_pass_interventions_replayed': len(VARIANTS) * 9,
          'scope': 'source/input/output hashes; exact baseline and single-pass intervention replay; saved MC means/variances; predictions, metrics and freeze receipt; no claim of a repaired model',
          'host': platform.node(), 'github_sha': os.environ.get('GITHUB_SHA')})
    print('CONTEXT_DIAGNOSTICS_VERIFIED', files, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--candidate', type=Path, default=EXP / 'sparse_hetero_panel/36174478400-1')
    parser.add_argument('--original', type=Path, default=frozen.control.ORIGINAL)
    parser.add_argument('--cache', type=Path, default=frozen.panel.CACHE)
    parser.add_argument('--stack', type=Path, default=frozen.panel.SOURCE / 'stack')
    parser.add_argument('--freeze', type=Path, default=Path('configs/frozen_direct_mil_1500_clean_2026-09-25.json'))
    parser.add_argument('--assets', type=Path, default=frozen.control.ORIGINAL / 'assets/assets.npz')
    parser.add_argument('--asset-metadata', type=Path, default=frozen.control.ORIGINAL / 'assets/metadata.json')
    parser.add_argument('--deg', type=Path, default=EXP / 'sparse_hetero_inputs/deg_assets.npz')
    parser.add_argument('--deg-metadata', type=Path, default=EXP / 'sparse_hetero_inputs/metadata.json')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(plain(core.self_test()), allow_nan=False)); return
    if args.out is None:
        parser.error('--out is required')
    verify(args) if args.verify else run(args)


if __name__ == '__main__':
    main()
