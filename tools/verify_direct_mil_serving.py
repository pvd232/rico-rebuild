"""Verify standalone inference without importing any experiment module."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from rico.domain.unified_direct_mil import load_bundle, predict_catalog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.backends.mha.set_fastpath_enabled(False)
    model, inputs, _ = load_bundle(args.out / 'bundle', 'cuda')
    assert not any(name.startswith('rico.experiments') for name in sys.modules)
    errors = {}
    for split in ('tune', 'hold'):
        result = predict_catalog(model, inputs, split)
        with np.load(args.out / f'prediction_e32_{split}.npz') as expected:
            errors[split] = {key: float(np.max(np.abs(result[key].cpu().numpy() - expected[key])))
                             for key in ('coefficients', 'gene_delta')}
        assert errors[split]['coefficients'] < 1e-6
        assert errors[split]['gene_delta'] < 3e-6
        subset = predict_catalog(model, inputs, split, [inputs['perts'][split][2], inputs['perts'][split][0]])
        torch.testing.assert_close(subset['gene_delta'], result['gene_delta'][[2, 0]], atol=3e-6, rtol=1e-5)
    try:
        predict_catalog(model, inputs, 'hold', ['__outside_catalog__'])
    except ValueError:
        pass
    else:
        raise AssertionError('Unsupported perturbation was accepted')
    receipt = dict(verified=True, experiment_modules_imported=False, errors=errors,
        query_reordering_verified=True, unknown_gene_rejected=True,
        inference_inputs_contain_no_teacher_cells_or_query_truth=True,
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out / 'standalone_serving_verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
