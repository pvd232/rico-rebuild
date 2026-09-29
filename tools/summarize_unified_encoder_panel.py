"""Read completed unified encoder results; no fitting or model selection."""
from pathlib import Path
import argparse
import base64
import gzip
import json
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.out
    names = ('summary', 'selected', 'manifest', 'runner_verification', 'cloud_results.ref', 'predeclared_policy')
    bundle = {name.replace('.', '_'): json.loads((root / (name + '.json')).read_text()) for name in names}
    summary = bundle['summary']
    contrasts = [
        ('ag_ppi', 'ag_pca_ppi'),
        ('ag_genept_ppi', 'ag_ppi'),
        ('genept_ppi', 'genept_mlp'),
        ('genept_hetero', 'genept_ppi'),
        ('raw_prior_mlp', 'aligned_legacy'),
    ]
    rng = np.random.default_rng(20260925)
    comparisons = {}
    with np.load(root / 'hold_row_scores.npz', allow_pickle=False) as rows:
        for first, second in contrasts:
            for mode in ('matched_epoch8', 'tune_selected_epochs'):
                e1 = 8 if mode == 'matched_epoch8' else summary['selected_epoch_by_arm'][first]
                e2 = 8 if mode == 'matched_epoch8' else summary['selected_epoch_by_arm'][second]
                c1, c2 = f'{first}@{e1}', f'{second}@{e2}'
                diff = rows[c1].astype(np.float64) - rows[c2].astype(np.float64)
                if not np.isfinite(diff).all():
                    raise ValueError('Nonfinite paired comparison')
                si = rng.integers(diff.shape[0], size=(2000, diff.shape[0]))
                pi = rng.integers(diff.shape[1], size=(2000, diff.shape[1]))
                sampled = diff[si[:, :, None], pi[:, None, :]].mean((1, 2))
                comparisons[f'{first}_minus_{second}/{mode}'] = {
                    'first': c1, 'second': c2,
                    'tune_mean_difference': summary['aggregate_tune'][c1]['mean'] - summary['aggregate_tune'][c2]['mean'],
                    'hold_mean_difference': float(diff.mean()),
                    'hold_seed_differences': diff.mean(1).tolist(),
                    'hold_seed_wins': int((diff.mean(1) > 0).sum()),
                    'hold_crossed_bootstrap_ci95': np.quantile(sampled, [.025, .975]).tolist(),
                }
    bundle['descriptive_pairwise_comparisons'] = comparisons
    bundle['comparison_caveat'] = 'Post-evaluation descriptive comparisons; bootstrap omits model-selection uncertainty and repeated HOLD reuse. These comparisons do not alter the saved TUNE selection.'
    print('UNIFIED_BUNDLE_B64 ' + base64.b64encode(gzip.compress(json.dumps(bundle).encode())).decode())

if __name__ == '__main__':
    main()
