"""Read-only analysis of saved Direct-MIL predictions and FIT-neighbor support.

No models are trained and no response-derived feature transform is fitted here.
Bins are frozen from FIT-only, leave-self-out support, then shared by TUNE/HOLD.
The Family64 inputs themselves remain the existing supervised all-FIT features;
this does not convert those inputs into a cross-fitted representation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path('/home/machina/rico-controlstate-stopping-experiment')
SPLITS = ('fit', 'tune', 'hold')
SEEDS = (123460, 123461, 123462)
ARMS = ('baseline', 'graph', 'graph_text', 'graph_identity_0.1', 'graph_identity_0')
CONTRASTS = {
    'graph_minus_baseline': ('graph', 'baseline'),
    'graph_text_minus_baseline': ('graph_text', 'baseline'),
    'graph_text_minus_graph': ('graph_text', 'graph'),
    'identity_0.1_minus_graph': ('graph_identity_0.1', 'graph'),
    'identity_0_minus_graph': ('graph_identity_0', 'graph'),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def pearson_rows(a, b):
    # Match rico.eval.metrics.pearson_rows, including its epsilon placement.
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def top_support(features, k):
    norm = {s: normalize(np.asarray(x, np.float64)) for s, x in features.items()}
    result = {}
    for split in SPLITS:
        sim = norm[split] @ norm['fit'].T
        if split == 'fit':
            np.fill_diagonal(sim, -np.inf)
        result[split] = np.partition(sim, -k, axis=1)[:, -k:].mean(1)
    return result


def boot_summary(delta, rng, reps):
    """Crossed bootstrap resamples both student seeds and perturbation rows."""
    if delta.shape[1] == 0:
        return {'n': 0, 'mean': None, 'seed_means': [], 'crossed_bootstrap_ci95': None}
    values = np.empty(reps)
    for i in range(reps):
        si = rng.integers(delta.shape[0], size=delta.shape[0])
        gi = rng.integers(delta.shape[1], size=delta.shape[1])
        values[i] = delta[si[:, None], gi[None, :]].mean()
    return {'n': delta.shape[1], 'mean': float(delta.mean()),
            'seed_means': delta.mean(1).tolist(),
            'crossed_bootstrap_ci95': np.quantile(values, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel', type=Path, default=ROOT / 'seed_identity_panel/36155519741-1')
    parser.add_argument('--features', type=Path, default=ROOT / 'targeted_architecture_audit/36146908076-1/features.npz')
    parser.add_argument('--truth', type=Path, default=ROOT / 'strict_fit_only_1500/global_control_scoring_truth.npz')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {str(p): sha(p) for p in (args.features, args.truth, Path(__file__))}
    with np.load(args.features, allow_pickle=False) as z:
        x = {s: np.asarray(z[f'input_{s}'], np.float64) for s in SPLITS}
        perts = {s: z[f'perts_{s}'].astype(str) for s in SPLITS}
    family_mean, family_std = x['fit'][:, :64].mean(0), x['fit'][:, :64].std(0).clip(1e-6)
    support = {
        'family_knn16_mean_cosine': top_support({s: (x[s][:, :64] - family_mean) / family_std for s in SPLITS}, 16),
        'ppi112_knn4_mean_cosine': top_support({s: x[s][:, 64:] for s in SPLITS}, 4),
    }
    topology = args.panel / 'graph_assets/graph_topology_and_donors.npz'
    hashes[str(topology)] = sha(topology)
    with np.load(topology, allow_pickle=False) as z:
        support['ppi_direct_fit_anchor_mass'] = {}
        for s in SPLITS:
            observed = np.asarray(z[f'observed_{s}'], bool)
            weights = np.asarray(z[f'root_weight_{s}'], np.float64)
            assert observed.shape == (len(perts[s]), 21)
            assert not observed[:, 0].any()
            support['ppi_direct_fit_anchor_mass'][s] = (observed[:, 1:5] * weights).sum(1)
    thresholds = {name: float(np.median(values['fit'])) for name, values in support.items()}
    # Freeze the definition before opening evaluation response arrays.
    policy = {
        'support_thresholds_fit_median': thresholds,
        'weak_bin': 'support <= FIT median', 'strong_bin': 'support > FIT median',
        'fit_self_removed_from_support_neighbors': True,
        'new_response_fitting': False, 'bootstrap_replicates': args.bootstrap,
        'seeds': list(SEEDS), 'arms': list(ARMS),
        'family64_caveat': 'Existing supervised Family64 has in-sample FIT response influence. Its FIT support threshold can reflect that shift; support binning is not full cross-fitting.',
    }
    (args.out / 'policy.json').write_text(json.dumps(policy, indent=2) + '\n')
    rows = {}
    with np.load(args.truth, allow_pickle=False) as z:
        for s in ('tune', 'hold'):
            np.testing.assert_array_equal(z[f'perts_{s}'].astype(str), perts[s])
            truth = np.asarray(z[f'global_delta_{s}'], np.float32)
            rows[s] = {}
            for arm in ARMS:
                values = []
                for seed in SEEDS:
                    path = args.panel / 'runs' / arm / str(seed) / f'{s}.npz'
                    hashes[str(path)] = sha(path)
                    with np.load(path, allow_pickle=False) as pred:
                        np.testing.assert_array_equal(pred['perts'].astype(str), perts[s])
                        values.append(pearson_rows(pred['gene_delta'], truth))
                rows[s][arm] = np.stack(values)
    rng = np.random.default_rng(20260925)
    result = {'hostname': platform.node(), 'policy': policy, 'source_hashes': hashes, 'split_summary': {}, 'support': {}}
    for s in ('tune', 'hold'):
        result['split_summary'][s] = {
            'n': len(perts[s]),
            'scores': {arm: {'mean': float(v.mean()), 'seed_means': v.mean(1).tolist()} for arm, v in rows[s].items()},
            'contrasts': {name: boot_summary(rows[s][a] - rows[s][b], rng, args.bootstrap) for name, (a, b) in CONTRASTS.items()},
        }
    arrays = {}
    for s in SPLITS:
        arrays[f'perts_{s}'] = perts[s]
        for name, values in support.items():
            arrays[f'{name}_{s}'] = values[s]
        if s != 'fit':
            for arm, values in rows[s].items():
                arrays[f'pearson_rows_{arm}_{s}'] = values
    for name, values in support.items():
        metric = {'fit_median_threshold': thresholds[name], 'distributions': {}, 'split_bins': {}, 'common_bin_weight_adjusted': {}}
        for s in SPLITS:
            metric['distributions'][s] = {'mean': float(values[s].mean()), 'quantiles_0_25_50_75_100': np.quantile(values[s], [0, .25, .5, .75, 1]).tolist(), 'weak_n': int((values[s] <= thresholds[name]).sum()), 'strong_n': int((values[s] > thresholds[name]).sum())}
        for s in ('tune', 'hold'):
            bins = {}
            for label, mask in [('weak', values[s] <= thresholds[name]), ('strong', values[s] > thresholds[name])]:
                bins[label] = {'n': int(mask.sum()), 'scores': {a: float(v[:, mask].mean()) if mask.any() else None for a, v in rows[s].items()},
                               'contrasts': {cn: boot_summary(rows[s][a][:, mask] - rows[s][b][:, mask], rng, args.bootstrap) for cn, (a, b) in CONTRASTS.items()}}
            metric['split_bins'][s] = bins
            metric.setdefault('spearman_support_vs_gain', {})[s] = {}
            for cn, (a, b) in CONTRASTS.items():
                metric['spearman_support_vs_gain'][s][cn] = float(spearmanr(values[s], (rows[s][a] - rows[s][b]).mean(0)).statistic)
        # Descriptive common-mixture calculation, not a causal adjustment.
        weights = np.array([sum(metric['split_bins'][s][b]['n'] for s in ('tune', 'hold')) for b in ('weak', 'strong')], float)
        weights /= weights.sum()
        for cn in CONTRASTS:
            adjusted = {'pooled_weights_weak_strong': weights.tolist()}
            for s in ('tune', 'hold'):
                means = [metric['split_bins'][s][b]['contrasts'][cn]['mean'] for b in ('weak', 'strong')]
                adjusted[s] = float(weights @ means) if all(v is not None for v in means) else None
            metric['common_bin_weight_adjusted'][cn] = adjusted
        result['support'][name] = metric
    result['limitations'] = [
        'Diagnostic uses already observed TUNE and HOLD outcomes; it is exploratory and cannot select an independently validated winner.',
        'Three matched student seeds share the same teacher, data split, feature construction and response decoder.',
        'Crossed bootstrap intervals are descriptive and ignore prior model selection and repeated HOLD reuse.',
        'A weak-support bin means weaker support relative to the FIT reference; it does not establish absence of close biological neighbors or out-of-distribution generalization.',
        'PPI112 cosine measures the student feature block. PPI direct FIT-anchor mass measures the actual graph root edges; these are different support definitions.',
        'Common-bin-weight adjustment controls only a coarse marginal support mixture and cannot identify the cause of TUNE/HOLD ranking differences.',
    ]
    np.savez_compressed(args.out / 'per_gene_support_and_scores.npz', **arrays)
    (args.out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

