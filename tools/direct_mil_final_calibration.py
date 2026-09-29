"""Final bounded, TUNE-selected response-gain comparison. No model training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from rico.eval.metrics import pearson_delta

SOURCE = Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_full_transfer/36539353635-1')
GAINS = (.8, .9, 1., 1.1, 1.2)
SPLITS = ('tune', 'hold')
BASELINE = 'teacher25_e16_t20_f4_valid_cell_normalization_metric003_s123460'
FOLDERS = {'baseline_e16': 'reference/arms/'+BASELINE,
    'package_graph_e16': 'arms/package_graph_genept_s123460/epoch16',
    'package_graph_e32': 'arms/package_graph_genept_s123460/epoch32'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def data():
    verified = read(SOURCE/'runner_verification.json')
    assert verified['verified'] and verified['prediction_replay_max_error'] == 0.
    cloud = read(SOURCE/'cloud_results.ref.json'); assert cloud['all_cloud_files_verified']
    rows = read(SOURCE/'results.json')
    immutable = {r['path']:r['sha256'] for r in read(SOURCE/'source_receipts.json')['files']}
    for model, folder in FOLDERS.items():
        if model.startswith('package'):
            row = next(r for r in rows if r['variant']=='package_graph_genept' and
                       r['student_epoch']==int(model.rsplit('e',1)[1]))
            for split in SPLITS: immutable[folder+'/'+split+'.npz'] = row['prediction_sha256'][split]
    required = ['active/parent/fixed/'+name+'.npz' for name in ('decoder','shifts')]
    required += ['active/parent/labels/'+s+'.npz' for s in SPLITS]
    required += [folder+'/'+s+'.npz' for folder in FOLDERS.values() for s in SPLITS]
    for rel in required: assert sha(SOURCE/rel) == immutable[rel], rel
    decoder = arrays(SOURCE/'active/parent/fixed/decoder.npz')['decoder']
    shifts = arrays(SOURCE/'active/parent/fixed/shifts.npz')
    predictions = {}; checked = {}
    for model, folder in FOLDERS.items():
        predictions[model] = {}
        for split in SPLITS:
            z = arrays(SOURCE/folder/(split+'.npz'))
            response = z['coefficients']@decoder.T
            # Gain1 must reconstruct the saved prediction exactly before calibration.
            np.testing.assert_array_equal(response+shifts[split], z['gene_delta'])
            predictions[model][split] = dict(response=response, perts=z['perts'])
            checked[model+'_'+split] = 0.
    return predictions, shifts, {rel:immutable[rel] for rel in required}, cloud, checked


def score(predictions, shifts, model, split, gain):
    return np.asarray(np.float32(gain)*predictions[model][split]['response']+shifts[split], np.float32)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    predictions, shifts, hashes, cloud, checks = data()
    write(out/'protocol.json', dict(github_run_id=os.environ['GITHUB_RUN_ID'], source_commit=os.environ['GITHUB_SHA'],
        source_run='36539353635', source_viper=cloud['snapshot'], inputs=hashes,
        models=FOLDERS, response_gains=GAINS, formula='gain * (coefficients @ aligned_decoder.T) + fixed_ridge10000_shift',
        selection='Highest TUNE PD over gain per checkpoint, then highest TUNE per family; ties favor gain closest to1 and earlier epoch',
        training=False, new_teacher=False, new_student=False, ridge_retuned=False,
        baseline_calibrated_with_same_grid=True, final_tweak=True, no_adaptive_grid_expansion=True,
        HOLD_is_independent_test=False))
    tune = arrays(SOURCE/'active/parent/labels/tune.npz')
    rows = []
    for model in FOLDERS:
        np.testing.assert_array_equal(predictions[model]['tune']['perts'], tune['perts'])
        for gain in GAINS:
            value = score(predictions, shifts, model, 'tune', gain)
            rows.append(dict(model=model, gain=gain, TUNE_PD=float(pearson_delta(value, tune['gene_delta']))))
    def best(options):
        return max(options, key=lambda r:(r['TUNE_PD'], -abs(r['gain']-1), -int(r['model'].rsplit('e',1)[1])))
    selected = {model:best([r for r in rows if r['model']==model]).copy() for model in FOLDERS}
    family = {'baseline':selected['baseline_e16'].copy(),
        'package':best([selected[n] for n in FOLDERS if n.startswith('package')]).copy()}
    selection = dict(per_checkpoint=selected, per_family=family, selection_split='TUNE', HOLD_read_for_selection=False)
    write(out/'tune_selection.json', selection)
    selection_hash = sha(out/'tune_selection.json')
    # Save selected predictions before reading any HOLD truth.
    for name,row in family.items():
        folder = out/name; folder.mkdir()
        for split in SPLITS:
            np.savez_compressed(folder/(split+'.npz'),
                gene_delta=score(predictions, shifts, row['model'], split, row['gain']),
                perts=predictions[row['model']][split]['perts'])
    write(out/'prediction_freeze.json', dict(selection_sha256=selection_hash,
        predictions={str(p.relative_to(out)):sha(p) for p in out.glob('*/*.npz')}))
    hold = arrays(SOURCE/'active/parent/labels/hold.npz')
    for row in rows:
        np.testing.assert_array_equal(predictions[row['model']]['hold']['perts'], hold['perts'])
        row['HOLD_PD'] = float(pearson_delta(score(predictions, shifts, row['model'], 'hold', row['gain']), hold['gene_delta']))
    lookup = {(r['model'],r['gain']):r for r in rows}
    expected = {'baseline_e16':(.36634776242564815,.5895896176869082),
        'package_graph_e16':(.3658478606485858,.5898657097562271),
        'package_graph_e32':(.36560619075176115,.5897486775579318)}
    for model,(t,h) in expected.items():
        assert abs(lookup[model,1.]['TUNE_PD']-t) < 1e-12
        assert abs(lookup[model,1.]['HOLD_PD']-h) < 1e-12
    summary = dict(selected={name:lookup[row['model'],row['gain']] for name,row in family.items()},
        per_checkpoint={name:lookup[row['model'],row['gain']] for name,row in selected.items()},
        uncalibrated={model:lookup[model,1.] for model in FOLDERS},
        recommendation='Retain the candidate with best TUNE; report HOLD without reselection.',
        source_prediction_reconstruction=checks, selection_sha256=selection_hash,
        stopped_after_predeclared_grid=True, additional_training=False)
    winner = best(list(summary['selected'].values()))
    summary['TUNE_selected_final'] = winner
    summary['package_minus_calibrated_baseline_HOLD'] = summary['selected']['package']['HOLD_PD']-summary['selected']['baseline']['HOLD_PD']
    assert sha(out/'tune_selection.json') == selection_hash
    write(out/'results.json', rows); write(out/'summary.json', summary)
    print('CALIBRATION', json.dumps(summary), flush=True)


def verify(out):
    predictions, shifts, hashes, _, _ = data()
    protocol = read(out/'protocol.json'); assert hashes == protocol['inputs']
    freeze = read(out/'prediction_freeze.json')
    assert sha(out/'tune_selection.json') == freeze['selection_sha256']
    selection = read(out/'tune_selection.json')
    for name, row in selection['per_family'].items():
        for split in SPLITS:
            path = out/name/(split+'.npz'); assert sha(path)==freeze['predictions'][str(path.relative_to(out))]
            np.testing.assert_array_equal(arrays(path)['gene_delta'], score(predictions, shifts, row['model'], split, row['gain']))
    truth = {s:arrays(SOURCE/'active/parent/labels'/(s+'.npz'))['gene_delta'] for s in SPLITS}
    for row in read(out/'results.json'):
        for s in SPLITS:
            actual = float(pearson_delta(score(predictions, shifts, row['model'], s, row['gain']), truth[s]))
            assert actual == row[s.upper()+'_PD']
    write(out/'runner_verification.json', dict(verified=True, predictions_exact=True,
        all_15_gain_scores_exact=True, source_hashes_unchanged=True,
        TUNE_selection_frozen_before_HOLD=True, new_training=False))
    print('FINAL_CALIBRATION_VERIFIED', flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase', choices=('run','verify'))
    p.add_argument('--out', required=True, type=Path);args=p.parse_args()
    globals()[args.phase](args.out)
