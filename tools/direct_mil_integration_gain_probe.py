"""Compare the two parental response gains using TUNE; score selected HOLD once."""
import argparse
import json
from pathlib import Path

import numpy as np
from rico.eval.metrics import pearson_delta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-out', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    source = Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_integration_inputs_20260929/a')
    with np.load(source / 'parent/fixed/decoder.npz') as z:
        decoder = z['decoder']
    with np.load(source / 'parent/fixed/shifts.npz') as z:
        shifts = {s: z[s] for s in ('tune', 'hold')}
    with np.load(args.model_out / 'prediction_e32_tune.npz') as z:
        response = z['coefficients'] @ decoder.T
    with np.load(source / 'parent/labels/tune.npz') as z:
        truth = z['gene_delta']
    scores = {str(gain): float(pearson_delta(np.asarray(gain * response + shifts['tune'], np.float32), truth))
              for gain in (1., 1.1)}
    selected = float(max(scores, key=scores.get))
    with np.load(args.model_out / 'prediction_e32_hold.npz') as z:
        prediction = np.asarray(selected * (z['coefficients'] @ decoder.T) + shifts['hold'], np.float32)
    with np.load(source / 'parent/labels/hold.npz') as z:
        hold = float(pearson_delta(prediction, z['gene_delta']))
    result = dict(source=str(args.model_out), gains_from_parent_receipts=[1., 1.1],
        tune_scores=scores, selected_gain=selected, selected_HOLD=hold,
        selection='TUNE only; same existing ridge10000 shift; no refit, epoch selection, or ensemble')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
