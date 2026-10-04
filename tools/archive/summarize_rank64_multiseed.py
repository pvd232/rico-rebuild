"""Score the authorized, sealed A3 replicas and report all three fixed seeds."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import run_final_ablations as f
from evaluate_final_pass8_hold import CODE_HASH, TRUTH_HASH

CONFIG = Path('configs/final_rico_pass8_multiseed_20261001.json')


@torch.no_grad()
def main(a):
    assert a.authorized_hold_diagnostic
    torch.set_num_threads(1)
    started = time.perf_counter()
    cfg = json.loads(CONFIG.read_text())
    assert cfg['arms'] == ['A3'] and cfg['passes'] == 8
    assert f.code_hash() == cfg['scientific_code_sha256'] == CODE_HASH
    seals = {}
    for seed in cfg['new_seeds']:
        folder = a.out / f's{seed}'
        progress = json.loads((folder/'multiseed_progress.json').read_text())
        seal = json.loads((folder/'hold_multiseed/prediction_seal.json').read_text())
        assert progress['status'] == 'pass8_predictions_sealed'
        assert seal['status'] == 'complete' and seal['seed'] == seed
        assert seal['config_sha256'] == f.sha(CONFIG)
        assert seal['scientific_code_sha256'] == CODE_HASH
        assert [r['arm'] for r in seal['rows']] == ['A3']
        assert seal['checkpoint_files_unchanged'] and seal['model_states_unchanged']
        assert not seal['HOLD_outcome_access']
        seals[seed] = seal

    # Both new predictions are fixed before this separate CPU process reads HOLD.
    truth_path = f.j.r.SOURCE/'truth/hold.npz'
    assert f.sha(truth_path) == TRUTH_HASH
    truth = f.j.c.load(truth_path)
    tune_truth = f.j.c.load(f.j.r.SOURCE/'truth/tune.npz')
    target = torch.as_tensor(truth['historical'])
    assert target.shape == (272,5000)
    receipt = json.loads(Path(cfg['source_receipt']).read_text())
    reference = next(r for r in receipt['rows'] if r['arm'] == 'A3')
    old_scores_path = a.out/'hold_pass8_diagnostic_20261001/per_identity_scores.npz'
    assert f.sha(old_scores_path) == receipt['per_identity_scores_sha256']
    rows, manifests, streams, scores = [], [], [], {}
    for seed in cfg['seeds']:
        folder = a.out/f's{seed}'
        manifest = json.loads((folder/'manifest.json').read_text())
        history = json.loads((folder/'A3/training.json').read_text())
        assert history['epoch'] == 8 and history['seed'] == seed
        assert [r['epoch'] for r in history['history']] == list(range(1,9))
        assert sum(r['updates'] for r in history['history']) == 112
        assert all(r['examples'] == 1703 for r in history['history'])
        checkpoint_hash = f.sha(folder/'A3/latest.pt')
        assert checkpoint_hash == history['checkpoint_sha256']
        assert manifest['code_hash'] == CODE_HASH
        assert f.sha(folder/'common.pt') == manifest['common_sha256']
        assert f.sha(folder/'assets.pt') == manifest['assets_sha256']
        assert abs(json.loads((folder/'calibration_target.json').read_text())['target']-.05) < 1e-10
        manifests.append(manifest)
        streams.append([r['stream_sha256'] for r in history['history']])
        with np.load(folder/'A3/epoch8.npz') as tune:
            np.testing.assert_array_equal(tune['tune_rows'], np.arange(82))
            check = f.j.r.row_pd(torch.as_tensor(tune['tune_prediction']),
                                torch.as_tensor(tune_truth['historical'])).cpu().numpy()
            np.testing.assert_allclose(check,tune['tune_pd'],rtol=0,atol=3e-7)
            tune_pd = tune['tune_pd'].copy()
        if seed == cfg['reference_seed']:
            assert checkpoint_hash == reference['checkpoint_sha256']
            with np.load(old_scores_path) as previous:
                np.testing.assert_array_equal(previous['perts'],np.asarray(truth['perts']).astype(str))
                hold_pd = previous['A3'].copy()
            replay_error = reference['max_tune_prediction_replay_error']
            assert abs(float(hold_pd.mean())-reference['hold_PD']) < 1e-12
        else:
            seal = seals[seed]
            r = seal['rows'][0]
            assert checkpoint_hash == r['checkpoint_sha256'] and r['epoch'] == 8
            np.testing.assert_array_equal(seal['tune_perts'],np.asarray(tune_truth['perts']).astype(str))
            path = folder/'hold_multiseed'/r['prediction_file']
            assert f.sha(path) == r['prediction_sha256']
            with np.load(path) as data:
                np.testing.assert_array_equal(data['perts'],np.asarray(truth['perts']).astype(str))
                hold_pd = f.j.r.row_pd(torch.as_tensor(data['prediction']),target).cpu().numpy()
            replay_error = r['max_tune_prediction_replay_error']
        assert abs(float(tune_pd.mean())-history['history'][-1]['scores']['tune_PD']) < 3e-7
        assert np.isfinite(tune_pd).all() and np.isfinite(hold_pd).all()
        scores[f'tune_{seed}'], scores[f'hold_{seed}'] = tune_pd, hold_pd
        rows.append(dict(seed=seed,arm='A3',passes=8,tune_PD=float(tune_pd.mean()),
            hold_PD=float(hold_pd.mean()),reused=seed==cfg['reference_seed'],
            checkpoint_sha256=checkpoint_hash,common_sha256=manifest['common_sha256'],
            initialization_sha256=manifest['initial_receipt']['common_core_sha256'],
            max_tune_prediction_replay_error=replay_error,
            training_seconds=sum(h['training_seconds'] for h in history['history'])))
    for key in ('family_sha256','graph_sha256','upstream_references','response_basis_sha256'):
        assert all(m[key] == manifests[0][key] for m in manifests)
    assert len({r['initialization_sha256'] for r in rows}) == 3
    assert all(len({s[e] for s in streams}) == 3 for e in range(8))
    stats = {}
    for metric in ('tune_PD','hold_PD'):
        values = np.asarray([r[metric] for r in rows])
        stats[metric] = dict(mean=float(values.mean()),sample_SD=float(values.std(ddof=1)),
                             minimum=float(values.min()),maximum=float(values.max()))
    out = a.out/'rank64_multiseed'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'per_identity_scores.npz',
        tune_perts=np.asarray(tune_truth['perts']).astype(str),
        hold_perts=np.asarray(truth['perts']).astype(str),**scores)
    progress = [json.loads((a.out/f's{s}/multiseed_progress.json').read_text()) for s in cfg['new_seeds']]
    result = dict(status='complete',arm='A3',rank=64,passes=8,seeds=cfg['seeds'],rows=rows,
        statistics=stats,standard_deviation='Sample standard deviation across three predictor seeds (ddof=1).',
        metric=receipt['metric'],tune_identities=82,hold_identities=272,output_genes=5000,
        evaluation_role='Development HOLD; architecture was chosen after its seed123460 HOLD score was observed.',
        replication_scope='Fresh predictor and training randomness; fixed upstream FIT-derived assets. Not a raw-input rebuild.',
        comparison_scope='A3 only. No new baseline, rewiring, rank128 or other variants. No best-seed selection.',
        new_training_updates=sum(h['updates'] for seed in cfg['new_seeds'] for h in json.loads((a.out/f's{seed}/A3/training.json').read_text())['history']),
        discarded_preflight_updates=2,upstream_hashes_equal=True,initializations_and_streams_distinct=True,
        max_tune_prediction_replay_error=max(r['max_tune_prediction_replay_error'] for r in rows),
        new_seed_process_seconds=sum(p['elapsed_seconds'] for p in progress),
        new_seed_training_seconds=sum(r['training_seconds'] for r in rows if not r['reused']),
        HOLD_outcome_access=True,truth_sha256=TRUTH_HASH,scientific_code_sha256=CODE_HASH,
        config_sha256=f.sha(CONFIG),per_identity_scores_sha256=f.sha(out/'per_identity_scores.npz'),
        source_revision=os.environ.get('GITHUB_SHA'),run_id=os.environ.get('GITHUB_RUN_ID'),
        scoring_seconds=time.perf_counter()-started)
    assert result['new_training_updates'] == cfg['new_training_updates'] == 224
    f.fresh.write(out/'results.json',result)
    lines = ['# Rank-64 three-seed replication','',
        'A3 only, eight FIT passes per seed. Seed 123460 is reused; seeds 123461 and 123462 are fresh fits.','',
        '| Seed | TUNE PD | HOLD PD |','| --- | ---: | ---: |']
    lines += [f"| {r['seed']} | {r['tune_PD']:.6f} | {r['hold_PD']:.6f} |" for r in rows]
    lines += [f"| Mean ± sample SD | {stats['tune_PD']['mean']:.6f} ± {stats['tune_PD']['sample_SD']:.6f} | {stats['hold_PD']['mean']:.6f} ± {stats['hold_PD']['sample_SD']:.6f} |",'',
        f"Two new fits used {result['new_seed_training_seconds']:.1f} seconds of training and {result['new_seed_process_seconds']:.1f} seconds in the two resident worker processes, including loading, preparation and prediction.",'',
        'All three initializations and all eight training streams differ by seed. The scientific source, graph, upstream references, program basis and family grouping are fixed. TUNE checkpoint predictions were replayed before sealing HOLD predictions.','',
        'This measures predictor-seed variation on a development benchmark. A3 was chosen after the original HOLD evaluation. Other architectures were not replicated, so this result does not establish multi-seed superiority over the baseline. It is not the final raw-input training run.','']
    (out/'RANK64_MULTISEED_RESULTS.md').write_text('\n'.join(lines))
    print('RANK64_MULTISEED_COMPLETE',json.dumps(result),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--authorized-hold-diagnostic',action='store_true')
    main(p.parse_args())
