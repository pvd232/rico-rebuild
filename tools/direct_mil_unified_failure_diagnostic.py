"""Post-evaluation diagnostics of frozen unified-encoder artifacts; no fitting.

Three seeds at selected epochs and canonical-seed 8/16/32 trajectories are
examined. This is descriptive reuse of development HOLD, and changes neither
selection nor any model artifact.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path('/home/machina/rico-controlstate-stopping-experiment')
SEEDS = (123460, 123461, 123462)
MODES = ('full', 'q_only', 'identity_only', 'uniform')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def pearson_rows(a, b):
    # Exact definition from rico.eval.metrics.pearson_rows.
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)


def values(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def distribution(dst, prefix, x):
    x = values(x).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite diagnostic: ' + prefix)
    dst[prefix + '.mean'] = float(x.mean())
    for name, q in (('p10', .1), ('p50', .5), ('p90', .9)):
        dst[prefix + '.' + name] = float(np.quantile(x, q))


def representation(dst, prefix, x, fit, self_fit=False):
    unit = F.normalize(x, dim=1)
    centered = x.double() - x.double().mean(0)
    eigen = torch.linalg.eigvalsh(centered.T @ centered).clamp_min(0)
    total = eigen.sum().clamp_min(1e-30)
    proportions = eigen / total
    dst[prefix + '.centered_stable_rank'] = float((total / eigen.max().clamp_min(1e-30)).cpu())
    dst[prefix + '.centered_effective_rank'] = float(torch.exp(-(proportions * proportions.clamp_min(1e-30).log()).sum()).cpu())
    dst[prefix + '.total_coordinate_variance'] = float((total / len(x)).cpu())
    dst[prefix + '.pairwise_cosine_mean'] = float(((unit.sum(0).square().sum() - len(x)) / (len(x) * (len(x) - 1))).cpu())
    distribution(dst, prefix + '.norm', x.norm(dim=1))
    sim = unit @ F.normalize(fit, dim=1).T
    if self_fit:
        sim.fill_diagonal_(-torch.inf)
    top = sim.topk(16, dim=1).values
    distribution(dst, prefix + '.nearest_fit_cosine', top[:, 0])
    distribution(dst, prefix + '.top16_fit_cosine', top.mean(1))
    return top[:, 0]


def retrieval(dst, prefix, logits, memory, donor_response_similarity=None):
    weights = logits.softmax(1)
    entropy = -(weights * weights.clamp_min(1e-30).log()).sum(1)
    distribution(dst, prefix + '.entropy_effective_donors', entropy.exp())
    distribution(dst, prefix + '.inverse_simpson_donors', weights.square().sum(1).reciprocal())
    distribution(dst, prefix + '.top1_mass', weights.max(1).values)
    distribution(dst, prefix + '.top10_mass', weights.topk(10, dim=1).values.sum(1))
    top_donor = weights.argmax(1)
    count = torch.bincount(top_donor, minlength=memory.shape[0])
    dst[prefix + '.unique_top1_donors'] = int((count > 0).sum().cpu())
    dst[prefix + '.largest_top1_donor_query_fraction'] = float((count.max() / len(weights)).cpu())
    if donor_response_similarity is not None:
        distribution(dst, prefix + '.expected_donor_response_Pearson', (weights * donor_response_similarity).sum(1))
        distribution(dst, prefix + '.top1_donor_response_Pearson', donor_response_similarity.gather(1, top_donor[:, None]).squeeze(1))
        nearest = weights.topk(16, dim=1).indices
        distribution(dst, prefix + '.top16_donor_response_Pearson', donor_response_similarity.gather(1, nearest).mean(1))
    return weights @ memory


def spearman(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def paired(delta, rng, repeats):
    si = rng.integers(delta.shape[0], size=(repeats, delta.shape[0]))
    pi = rng.integers(delta.shape[1], size=(repeats, delta.shape[1]))
    sample = delta[si[:, :, None], pi[:, None, :]].mean((1, 2))
    return {'mean': float(delta.mean()), 'seed_means': delta.mean(1).tolist(),
            'seed_wins': int((delta.mean(1) > 0).sum()),
            'crossed_seed_perturbation_bootstrap_ci95': np.quantile(sample, [.025, .975]).tolist()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel', type=Path, default=ROOT / 'unified_encoder_panel/36160635802-1')
    parser.add_argument('--stack', type=Path, default=ROOT / 'direct_mil_1500_clean_recovery/stack')
    parser.add_argument('--cache', type=Path, default=ROOT / 'targeted_architecture_audit/36146908076-1')
    parser.add_argument('--truth', type=Path, default=ROOT / 'strict_fit_only_1500/global_control_scoring_truth.npz')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    summary = json.loads((args.panel / 'summary.json').read_text())
    selected = {arm: f'{arm}@{epoch}' for arm, epoch in summary['selected_epoch_by_arm'].items()}
    tensor = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=device)
    keys = F.normalize(tensor(np.load(args.cache / 'teacher_keys.npy', allow_pickle=False)), dim=1)
    with np.load(args.stack / 'response_target_bundle.npz', allow_pickle=False) as z:
        memory = tensor(z['coefficient_targets_fit'])
        decoder = tensor(z['response_decoder'])
        perts = {s: z['perts_' + s].astype(str) for s in ('fit', 'tune', 'hold')}
        response_gene_ids = z['response_gene_ids'].astype(str)
    truths = {}
    with np.load(args.truth, allow_pickle=False) as z:
        np.testing.assert_array_equal(response_gene_ids, z['response_gene_ids'].astype(str))
        for split in ('fit', 'tune', 'hold'):
            np.testing.assert_array_equal(perts[split], z['perts_' + split].astype(str))
            truths[split] = np.asarray(z['global_delta_' + split], np.float32)
    truth_norm = {s: np.linalg.norm(y - y.mean(1, keepdims=True), axis=1) for s, y in truths.items() if s != 'fit'}
    norm_bins = {s: np.digitize(v, np.quantile(v, [.25, .5, .75])) for s, v in truth_norm.items()}
    output = {'scope': 'Saved artifacts only; no fitting, graph/model changes, or new checkpoint selection. HOLD is repeatedly observed development data.',
              'device': str(device), 'script_sha256': sha(__file__),
              'metric': 'Mean row Pearson with centering and denominator +1e-8, identical to rico.eval.metrics.pearson_rows.',
              'teacher_alignment': 'FIT only. No held-out teacher keys exist in this diagnostic; nearest FIT-key cosine is not held-out teacher agreement.',
              'identity_only': 'Fixed inference counterfactual softmax(4*cos(z_query,z_FIT)); no retraining or weight selection.',
              'uniform': 'Mean FIT coefficient memory plus the unchanged per-query predicted control shift.',
              'fit': 'In-sample encoder representations with self donor excluded; not a cross-fitted estimate of generalization.',
              'seed_scope': 'All three seeds at each TUNE-selected arm epoch; canonical seed 123460 at other epochs. Full original three-seed training/score trajectories remain in summary.json.',
              'response_norm_bins': {s: {'quartile_edges': np.quantile(v, [.25, .5, .75]).tolist(),
                  'counts': np.bincount(norm_bins[s], minlength=4).tolist(),
                  'note': 'Descriptive within-split response-norm quartiles using observed labels; not model-selection strata.'} for s, v in truth_norm.items()},
              'aggregates': {}, 'seed_metrics': {}, 'selected_mode_contrasts': {}, 'selected_vs_legacy_response_bins': {},
              'replay_max_abs_coefficient_error': 0., 'replay_max_abs_PearsonDelta_error': 0.}
    all_rows = {}
    fit_memory = values(memory)
    centered_unit = lambda v: F.normalize(v - v.mean(1, keepdim=True), dim=1)
    coefficient_units = centered_unit(memory)
    response_similarity = {'fit': coefficient_units @ coefficient_units.T}
    gene_fit_units = centered_unit(tensor(truths['fit']))
    response_similarity.update({s: centered_unit(tensor(truths[s])) @ gene_fit_units.T for s in ('tune', 'hold')})
    oracle_metrics = {}
    oracle_logits = keys @ keys.T / .20
    oracle_logits.fill_diagonal_(-torch.inf)
    oracle_coefficient = values(retrieval(oracle_metrics, 'fit.teacher_key_oracle', oracle_logits, memory, response_similarity['fit']))
    oracle_metrics['fit.teacher_key_oracle.coefficient_MSE'] = float(np.square(oracle_coefficient - fit_memory).mean())
    oracle_metrics['fit.teacher_key_oracle.coefficient_row_Pearson'] = float(pearson_rows(oracle_coefficient, fit_memory).mean())
    output['teacher_key_oracle'] = oracle_metrics
    output['donor_response_similarity'] = 'FIT compares centered coefficient-target Pearson; TUNE/HOLD compare observed centered global-delta gene Pearson to FIT donors, with exact perturbation and response-gene axis checks. Diagnostic supervision only; not available to inference.'
    output['response_oracle_reference'] = {}
    for s, similarity in response_similarity.items():
        ref = similarity.clone()
        if s == 'fit':
            ref.fill_diagonal_(-torch.inf)
        output['response_oracle_reference'][s] = {
            'maximum_donor_response_Pearson_mean': float(ref.max(1).values.mean().cpu()),
            'random_donor_response_Pearson_mean': float(((similarity.sum(1) - similarity.diag()) / (len(similarity) - 1)).mean().cpu()) if s == 'fit' else float(similarity.mean().cpu())}
    for config, seed_rows in sorted(summary['results'].items()):
        metrics_by_seed = []
        all_rows[config] = {s: {mode: [] for mode in MODES} for s in ('tune', 'hold')}
        output['seed_metrics'][config] = {}
        seeds_to_evaluate = SEEDS if config in selected.values() else (SEEDS[0],)
        for seed in seeds_to_evaluate:
            saved = seed_rows[str(seed)]
            folder = args.panel / 'runs' / saved['arm'] / str(seed) / str(saved['epoch'])
            metrics = {}
            with np.load(folder / 'fit_identity.npz', allow_pickle=False) as z:
                np.testing.assert_array_equal(perts['fit'], z['perts'].astype(str))
                fit_z, fit_q = tensor(z['identity_z']), tensor(z['student_query'])
            representation(metrics, 'fit.identity', fit_z, fit_z, True)
            representation(metrics, 'fit.query', fit_q, fit_q, True)
            distribution(metrics, 'fit.query_own_teacher_cosine', (F.normalize(fit_q, dim=1) * keys).sum(1))
            logits_q = F.normalize(fit_q, dim=1) @ keys.T / .20
            logits_z = 4. * (F.normalize(fit_z, dim=1) @ F.normalize(fit_z, dim=1).T)
            rank = 1 + (logits_q > logits_q.diag()[:, None]).sum(1)
            distribution(metrics, 'fit.query_own_teacher_rank', rank)
            metrics['fit.query_own_teacher_top1_fraction'] = float((rank == 1).float().mean().cpu())
            row_mask = ~torch.eye(len(memory), dtype=torch.bool, device=device)
            for label, logits in (('query', logits_q), ('identity', logits_z)):
                score_rows = logits[row_mask].reshape(len(memory), -1)
                response_rows = response_similarity['fit'][row_mask].reshape(len(memory), -1)
                distribution(metrics, 'fit.' + label + '.donor_score_response_similarity_row_Pearson', (centered_unit(score_rows) * centered_unit(response_rows)).sum(1))
            for mode, logits in (('full', logits_q + logits_z), ('q_only', logits_q), ('identity_only', logits_z)):
                logits = logits.clone()
                logits.fill_diagonal_(-torch.inf)
                coeff = values(retrieval(metrics, 'fit.' + mode, logits, memory, response_similarity['fit']))
                metrics['fit.' + mode + '.coefficient_MSE'] = float(np.square(coeff - fit_memory).mean())
                metrics['fit.' + mode + '.coefficient_row_Pearson'] = float(pearson_rows(coeff, fit_memory).mean())
            train = saved.get('training')
            if train:
                for field in ('loss', 'coefficient_MSE', 'coefficient_corr_loss', 'identity_loss', 'parameter_count'):
                    if field in train:
                        metrics['training.' + field] = float(train[field])
            for split in ('tune', 'hold'):
                with np.load(folder / (split + '.npz'), allow_pickle=False) as z:
                    np.testing.assert_array_equal(perts[split], z['perts'].astype(str))
                    identity, query = tensor(z['identity_z']), tensor(z['student_query'])
                    representation(metrics, split + '.identity', identity, fit_z)
                    representation(metrics, split + '.query', query, fit_q)
                    logits_q = F.normalize(query, dim=1) @ keys.T / .20
                    logits_z = 4. * (F.normalize(identity, dim=1) @ F.normalize(fit_z, dim=1).T)
                    distribution(metrics, split + '.query_nearest_teacher_key_cosine', logits_q.max(1).values * .20)
                    distribution(metrics, split + '.query_logits_row_std', logits_q.std(1, unbiased=False))
                    distribution(metrics, split + '.identity_logits_row_std', logits_z.std(1, unbiased=False))
                    for label, logits in (('query', logits_q), ('identity', logits_z)):
                        distribution(metrics, split + '.' + label + '.donor_score_response_similarity_row_Pearson', (centered_unit(logits) * centered_unit(response_similarity[split])).sum(1))
                    # Recover the already-predicted control shift algebraically.
                    # Original saved full/query-only gene deltas remain authoritative.
                    shift = tensor(z['gene_delta']) - tensor(z['coefficients']) @ decoder.T
                    for mode, logits in (('full', logits_q + logits_z), ('q_only', logits_q), ('identity_only', logits_z), ('uniform', torch.zeros_like(logits_q))):
                        coeff = retrieval(metrics, split + '.' + mode, logits, memory, response_similarity[split])
                        suffix = '' if mode == 'full' else '_q_only'
                        if mode in ('full', 'q_only'):
                            err = float(np.abs(values(coeff) - z['coefficients' + suffix]).max())
                            output['replay_max_abs_coefficient_error'] = max(output['replay_max_abs_coefficient_error'], err)
                            if err > 2e-5:
                                raise ValueError(f'Coefficient replay mismatch: {config}/{seed}/{split}/{mode}: {err}')
                            pred = np.asarray(z['gene_delta' + suffix], np.float32)
                        else:
                            pred = values(coeff @ decoder.T + shift)
                        rows = pearson_rows(pred, truths[split])
                        all_rows[config][split][mode].append(rows)
                        p = split + '.' + mode
                        metrics[p + '.PearsonDelta'] = float(rows.mean())
                        centered_pred = pred - pred.mean(1, keepdims=True)
                        pred_norm = np.linalg.norm(centered_pred, axis=1)
                        metrics[p + '.between_perturbation_prediction_variance_ratio_to_truth'] = float(np.var(pred, axis=0).sum() / max(np.var(truths[split], axis=0).sum(), 1e-30))
                        metrics[p + '.between_perturbation_coefficient_variance_ratio_to_fit_memory'] = float(coeff.var(0, unbiased=False).sum().cpu() / memory.var(0, unbiased=False).sum().cpu())
                        distribution(metrics, p + '.centered_prediction_truth_norm_ratio', pred_norm / np.maximum(truth_norm[split], 1e-12))
                        distribution(metrics, p + '.row_RMSE', np.sqrt(np.square(pred - truths[split]).mean(1)))
                        metrics[p + '.response_norm_vs_Pearson_spearman'] = spearman(truth_norm[split], rows)
                        for quartile in range(4):
                            metrics[p + f'.response_norm_quartile{quartile + 1}_PearsonDelta'] = float(rows[norm_bins[split] == quartile].mean())
                        if mode == 'full':
                            err = abs(float(rows.mean()) - saved[split + '_PearsonDelta'])
                            output['replay_max_abs_PearsonDelta_error'] = max(output['replay_max_abs_PearsonDelta_error'], err)
                            if err > 1e-8:
                                raise ValueError('PearsonDelta implementation mismatch')
                for rep in ('identity', 'query'):
                    metrics[split + '.' + rep + '.variance_relative_to_fit'] = metrics[split + '.' + rep + '.total_coordinate_variance'] / max(metrics['fit.' + rep + '.total_coordinate_variance'], 1e-30)
            metrics_by_seed.append(metrics)
            output['seed_metrics'][config][str(seed)] = {k: v for k, v in metrics.items() if k.endswith(('.PearsonDelta', '.coefficient_MSE', '.coefficient_row_Pearson', 'own_teacher_cosine.mean'))}
        names = sorted(set.intersection(*(set(m) for m in metrics_by_seed)))
        output['aggregates'][config] = {k: {'mean': float(np.mean([m[k] for m in metrics_by_seed])), 'seed_sd': float(np.std([m[k] for m in metrics_by_seed], ddof=1)) if len(metrics_by_seed) > 1 else None}
            for k in names if all(m[k] is not None for m in metrics_by_seed)}
        print('FAILURE_DIAGNOSTIC_DONE', config, flush=True)
    rng = np.random.default_rng(20260926)
    baseline = selected['aligned_legacy']
    for arm, config in selected.items():
        output['selected_mode_contrasts'][arm] = {}
        output['selected_vs_legacy_response_bins'][arm] = {}
        for split in ('tune', 'hold'):
            rows = {mode: np.stack(all_rows[config][split][mode]) for mode in MODES}
            output['selected_mode_contrasts'][arm][split] = {
                f'full_minus_{mode}': paired(rows['full'] - rows[mode], rng, args.bootstrap)
                for mode in MODES if mode != 'full'}
            delta = rows['full'] - np.stack(all_rows[baseline][split]['full'])
            output['selected_vs_legacy_response_bins'][arm][split] = {
                f'quartile{q + 1}': paired(delta[:, norm_bins[split] == q], rng, args.bootstrap) for q in range(4)}
    output['bootstrap_caveat'] = 'Paired crossed resampling of seeds and perturbation rows; descriptive only, omits checkpoint/model-selection uncertainty, dependence between biological targets, and repeated HOLD reuse.'
    output['selected_configuration_by_arm'] = selected
    output['input_hashes'] = {str(p): sha(p) for p in (args.panel / 'summary.json', args.cache / 'teacher_keys.npy', args.stack / 'response_target_bundle.npz', args.truth)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print('FAILURE_DIAGNOSTIC_B64 ' + base64.b64encode(gzip.compress(json.dumps(output, allow_nan=False).encode())).decode(), flush=True)


if __name__ == '__main__':
    main()
