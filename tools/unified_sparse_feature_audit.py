"""Frozen feature scaling audit; no retraining or preprocessing refit."""
import argparse, base64, gzip, hashlib, json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = {'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'modalities': {}}
    with np.load(args.run / 'assets/assets.npz', allow_pickle=False) as a, np.load(args.run / 'assets/normalizers.npz', allow_pickle=False) as n:
        for name in ('raw_gene_family', 'raw_corum'):
            raw = a[name].astype(np.float64)
            mask = a[name + '_mask'].astype(bool)
            mean, scale = n[name + '_mean'], n[name + '_scale']
            floor = float(n[name + '_std_floor'])
            fit_rows = a['fit_indices'][mask[a['fit_indices']]]
            fit_std = raw[fit_rows].std(0)
            constant = fit_std == 0
            zero = constant & (mean == 0)
            floored = fit_std < floor
            block = {'dimensions': raw.shape[1], 'std_floor': floor, 'fit_observed_rows': len(fit_rows),
                     'constant_fit_columns': int(constant.sum()), 'zero_fit_columns': int(zero.sum()),
                     'floored_columns': int(floored.sum()), 'splits': {}}
            for split in ('fit', 'tune', 'hold'):
                rows = a[split + '_indices'][mask[a[split + '_indices']]]
                x = raw[rows]
                scaled = (x - mean) / scale
                novel_active = (x[:, zero] != 0)
                novel_energy = np.square(scaled[:, zero]).sum(1)
                total_energy = np.square(scaled).sum(1)
                shares = novel_energy / np.maximum(total_energy, 1e-30)
                row = {'observed_rows': len(rows),
                       'rows_with_nonzero_on_zero_fit_column': int(novel_active.any(1).sum()),
                       'zero_fit_columns_active_here': int(novel_active.any(0).sum()),
                       'count_nonzero_on_zero_fit_columns': int(novel_active.sum()),
                       'mean_fraction_normalized_energy_from_zero_fit_columns': float(shares.mean()),
                       'median_fraction_normalized_energy_from_zero_fit_columns': float(np.median(shares)),
                       'rows_gt90pct_energy_from_zero_fit_columns': int((shares > .9).sum()),
                       'raw_max_abs': float(np.abs(x).max()), 'scaled_max_abs': float(np.abs(scaled).max())}
                block['splits'][split] = row
            result['modalities'][name] = block
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print('SPARSE_DIAGNOSTIC_B64', base64.b64encode(gzip.compress(args.out.read_bytes())).decode(), flush=True)


if __name__ == '__main__':
    main()
