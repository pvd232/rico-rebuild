"""Freeze predictions before one HOLD-label read; no training or model selection.

The primary result is canonical seed 123457. The other two already trained seeds
are prespecified replications, not candidates for HOLD-based seed selection.
Accepted baseline and shared warm start are separate paired references. This is
an experimental receipt-based workflow, not a registered native Viper stage.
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

from rico.domain.hopfield import HopfieldEncoder, configure_reproducible_torch
from rico.domain.joint_identity_response import SpectralResponseRefiner
from rico.domain.response_targets import _ridge_predict
from rico.experiments import reconstruction_component_ablation_v05 as component
from rico.experiments.joint_identity_response_v05 import (
    EXPERIMENT, REGIMES, ROOT, assemble, correlation, episode, load_data,
    report, retrieval_weights, sha, write_json,
)
from rico.hashing import typed_array_sha256

SOURCE = EXPERIMENT / 'reconstruction_component_ablation_v05' / '36081364056'
PREVIOUS = component.SOURCE
SEEDS = (123457, 123458, 123459)
ARMS = ('accepted_frozen_baseline', 'frozen_warm_start', 'adapter_only')
CANDIDATE_SETTINGS = {
    123457: (50, 1600, 'adaptive_current'),
    123458: (1, 1200, 'adaptive_moderate'),
    123459: (1, 1200, 'adaptive_moderate'),
}
SOURCE_RECEIPT_SHA = '9ecf4d236bf460757b0b179c37a8771a021e936caa18f64a51b35a57411e278f'
SOURCE_SUMMARY_SHA = '9fc06ac095a0ceb4193efd92effb363517ea6795ce29580cd95e95e275060ae4'
SPEC_SHA = '51a18fe7b5f5a3baa484b2fb1e8620acb2ce6ca3576bd3c3c352e012b7af2ec2'


def validate_source() -> dict:
    component.validate_source(PREVIOUS)
    if sha(SOURCE / 'resolved_artifact_spec.json') != SOURCE_RECEIPT_SHA:
        raise RuntimeError('component receipt changed')
    if sha(SOURCE / 'summary.json') != SOURCE_SUMMARY_SHA:
        raise RuntimeError('component results changed')
    receipt = json.loads((SOURCE / 'resolved_artifact_spec.json').read_text())
    for relative, digest in receipt['outputs'].items():
        if sha(SOURCE / relative) != digest:
            raise RuntimeError('changed component artifact: ' + relative)
    for path, digest in receipt['code'].items():
        if sha(Path(path)) != digest:
            raise RuntimeError('changed source code: ' + path)
    for item in receipt['inputs'].values():
        if sha(Path(item['path'])) != item['sha256']:
            raise RuntimeError('changed frozen input: ' + item['path'])
    verified = json.loads((SOURCE / 'verification/verified_receipt.json').read_text())
    if verified['status'] != 'verified' or verified['replayed_checkpoints'] != 12:
        raise RuntimeError('component verification is missing')
    return receipt


def checkpoint_path(seed: int, arm: str) -> Path:
    if arm == 'accepted_frozen_baseline':
        return PREVIOUS / str(seed) / 'baseline.pt'
    return SOURCE / str(seed) / (arm + '.pt')


def check_manifest(out: Path) -> tuple[dict, dict]:
    freeze = json.loads((out / 'freeze_manifest.json').read_text())
    manifest = json.loads((out / 'prediction_manifest.json').read_text())
    if sha(out / 'freeze_manifest.json') != manifest['freeze_manifest_sha256']:
        raise RuntimeError('freeze manifest changed')
    if sha(Path(__file__)) != freeze['script_sha256']:
        raise RuntimeError('evaluation code changed after freezing')
    for entry in freeze['checkpoints']:
        if sha(Path(entry['path'])) != entry['sha256']:
            raise RuntimeError('frozen checkpoint changed')
    for relative, digest in manifest['outputs'].items():
        if sha(out / relative) != digest:
            raise RuntimeError('frozen prediction changed: ' + relative)
    return freeze, manifest


@torch.no_grad()
def predict(adapter: torch.nn.Module, fit: torch.Tensor, query: torch.Tensor,
            values: torch.Tensor, shift: torch.Tensor, policy: dict) -> torch.Tensor:
    adapter.eval()
    regime = next(r for r in REGIMES if r[0] == policy['regime'])
    weights = retrieval_weights(adapter(query) @ adapter(fit).T, policy['topk'], regime)
    prediction = weights @ values + shift
    if not torch.isfinite(prediction).all():
        raise RuntimeError('nonfinite prediction')
    return prediction


def prepare(out: Path) -> None:
    if (out / 'prediction_manifest.json').exists():
        check_manifest(out)
        report('HOLD_PREPARED_REUSE', {'path': str(out), 'hold_truth_decoded': False})
        return
    out.mkdir(parents=True, exist_ok=True)
    receipt = validate_source()
    records = []
    for seed in SEEDS:
        for arm in ARMS:
            path = checkpoint_path(seed, arm)
            payload = torch.load(path, map_location='cpu', weights_only=False)
            policy = payload['best']
            if arm == 'adapter_only':
                expected = CANDIDATE_SETTINGS[seed]
                if (policy['epoch'], policy['topk'], policy['regime']) != expected:
                    raise RuntimeError('candidate differs from TUNE-selected checkpoint')
                if not payload['train_adapter'] or payload['train_graph']:
                    raise RuntimeError('candidate is not adapter-only')
            records.append(dict(seed=seed, arm=arm, path=str(path), sha256=sha(path),
                                selected_policy=policy, adapter_state_sha256=component.state_digest(payload['adapter']),
                                graph_state_sha256=component.state_digest(payload['graph']) if 'graph' in payload else None))
    failed = EXPERIMENT / 'adapter_only_hold_once_v05' / '36081821113' / 'freeze_manifest.json'
    prior_freeze = json.loads(failed.read_text())
    if records != prior_freeze['checkpoints']:
        raise RuntimeError('candidates or policies changed since the pre-scoring schema failure')
    freeze = dict(study='adapter_only_hold_once_v05', source_run='36081364056',
        source_receipt_sha256=SOURCE_RECEIPT_SHA, source_summary_sha256=SOURCE_SUMMARY_SHA,
        repository_commit=os.environ.get('GITHUB_SHA'), run_id=os.environ.get('GITHUB_RUN_ID'),
        script_sha256=sha(Path(__file__)), source_code=receipt['code'], inputs=receipt['inputs'],
        specification_sha256=SPEC_SHA, checkpoints=records, seeds=list(SEEDS), primary_seed=123457,
        arms=list(ARMS), candidate='adapter_only', primary_metric='global_control_log1p_cp10k_pearson_delta',
        contrasts=[['adapter_only', 'accepted_frozen_baseline'], ['adapter_only', 'frozen_warm_start']],
        seed_aggregation='Arithmetic mean of separately scored fixed-seed models; no prediction ensemble and no seed selection',
        bootstrap=dict(samples=10000, seed=718, unit='HOLD perturbation; paired after averaging scores across fixed seeds'),
        training=False, selection=False, promotion=False, frozen_unix=time.time(),
        recovery=dict(run_id='36081821113', freeze_sha256=sha(failed), checkpoint_records_identical=True,
                      reason='Family64 uses a HOLD-proxy axis name; first attempt failed before any HOLD truth decoding.'),
        qualification='HOLD has been used in earlier developmental studies; this is not a newly untouched test split.')
    if (out / 'freeze_manifest.json').exists():
        raise FileExistsError('partial preparation requires explicit recovery, not overwriting the freeze')
    write_json(out / 'freeze_manifest.json', freeze)
    report('HOLD_FREEZE', freeze)

    device = torch.device('cuda')
    data = load_data(device, out)
    component.confirm_data_replay(data, out, PREVIOUS)
    if data['manifest'] != receipt['inputs']:
        raise RuntimeError('frozen input manifest mismatch')
    nf, nt = data['nf'], data['nt']
    with np.load(ROOT / 'cluster64_gnn.npz', allow_pickle=False) as z:
        hold_features_np = z['feature_hold_proxy'].copy()
        hold_axis = z['perts_hold'].astype(str)
    with np.load(ROOT / 'family64.npz', allow_pickle=False) as z:
        axis_key = 'perts_hold_proxy' if 'perts_hold_proxy' in z.files else 'perts_hold'
        report('HOLD_FAMILY_AXIS', dict(key=axis_key, available_keys=z.files))
        np.testing.assert_array_equal(z[axis_key].astype(str), hold_axis)
        np.testing.assert_array_equal(z['hgnc_ids_hold_proxy'].astype(str), data['ids'][nf + nt:])
    with np.load(ROOT / 'ctrl19_holdout.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['perts_hold'].astype(str), hold_axis)
        hold_control = (z['cluster_probability_hold'] @ z['cluster_decoder']).astype(np.float32)
        fit_control = z['ctrl19_fit'].copy()
    with np.load(ROOT / 'response_target_bundle.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['perts_hold'].astype(str), hold_axis)
        shift_fit = z['gene_shift_fit'].copy()
        gene_axis = z['response_gene_ids'].astype(str)
    # HOLD controls above are predicted from prior-only inputs. No observed HOLD response is read.
    shift_np = _ridge_predict(fit_control, shift_fit, hold_control, 0.1).astype(np.float32)
    hold_shift = torch.as_tensor(shift_np, device=device)
    original_hold = torch.as_tensor(hold_features_np, device=device)
    if hold_features_np.shape != (273, 192) or shift_np.shape != (273, 5000):
        raise RuntimeError('unexpected HOLD axis or shape')
    np.savez_compressed(out / 'prediction_axes_and_shift.npz', perts_hold=hold_axis,
                        response_gene_ids=gene_axis, hgnc_ids_hold=data['ids'][nf + nt:], predicted_shift=shift_np)
    tune_replays = []
    for record in records:
        seed, arm = record['seed'], record['arm']
        configure_reproducible_torch(seed, device, fast_cuda=True)
        payload = torch.load(record['path'], map_location=device, weights_only=False)
        adapter = HopfieldEncoder(192, 384, 128).to(device)
        adapter.load_state_dict(payload['adapter']); adapter.requires_grad_(False).eval()
        folder = out / str(seed); folder.mkdir(exist_ok=True)
        with torch.no_grad():
            if arm == 'accepted_frozen_baseline':
                fit, tune, hold = data['features']['fit'], data['features']['tune'], original_hold
            else:
                graph = SpectralResponseRefiner().to(device)
                graph.load_state_dict(payload['graph']); graph.requires_grad_(False).eval()
                predicted = episode(data, data['ridge'], data['support'], graph)
                with np.load(SOURCE / str(seed) / (arm + '_arrays.npz'), allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['perturbation_ids'].astype(str), data['ids'])
                    np.testing.assert_allclose(predicted.cpu().numpy(), z['response64'], rtol=1e-6, atol=1e-7)
                fit, tune = assemble(data, predicted, data['ridge'])
                hold = torch.cat((original_hold[:, :64], predicted[nf + nt:], original_hold[:, 128:]), dim=1)
                if component.state_digest(payload['graph']) != record['graph_state_sha256']:
                    raise RuntimeError('graph state differs from freeze')
                if arm == 'adapter_only':
                    warm = torch.load(checkpoint_path(seed, 'frozen_warm_start'), map_location='cpu', weights_only=False)
                    if component.state_digest(payload['graph']) != component.state_digest(warm['graph']):
                        raise RuntimeError('adapter-only candidate changed its frozen graph')
            tune_prediction = predict(adapter, fit, tune, data['values'], data['shift'], payload['best'])
            tune_scores = correlation(tune_prediction, data['truth']).cpu().numpy()
            expected = payload['best']['tune_pd']
            if abs(float(tune_scores.mean()) - expected) > 1e-7:
                raise RuntimeError('fixed TUNE policy failed replay before HOLD scoring')
            hold_prediction = predict(adapter, fit, hold, data['values'], hold_shift, payload['best'])
            # Fresh model instance: verify serialization/inference before opening HOLD truth.
            repeated = HopfieldEncoder(192, 384, 128).to(device)
            repeated.load_state_dict(payload['adapter']); repeated.requires_grad_(False).eval()
            replay = predict(repeated, fit, hold, data['values'], hold_shift, payload['best'])
            torch.testing.assert_close(hold_prediction, replay, rtol=0, atol=0)
            if component.state_digest(component.cpu_state(adapter)) != record['adapter_state_sha256']:
                raise RuntimeError('inference changed model weights')
        np.savez_compressed(folder / (arm + '_predictions.npz'),
            prediction=hold_prediction.cpu().numpy(), tune_scores=tune_scores,
            perts_hold=hold_axis, response_gene_ids=gene_axis)
        tune_replays.append(dict(seed=seed, arm=arm, expected_tune=expected,
                                replay_tune=float(tune_scores.mean()), prediction_replay_exact=True))
    write_json(out / 'tune_replay_checks.json', tune_replays)
    outputs = {str(p.relative_to(out)): sha(p) for p in out.rglob('*')
               if p.is_file() and p.suffix != '.log' and p.name != 'freeze_manifest.json'}
    manifest = dict(status='predictions_frozen', freeze_manifest_sha256=sha(out / 'freeze_manifest.json'),
                    outputs=outputs, prediction_count=len(records), hold_response_arrays_decoded=0,
                    completed_unix=time.time(), torch=torch.__version__, python=platform.python_version(),
                    device=torch.cuda.get_device_name(0))
    write_json(out / 'prediction_manifest.json', manifest)
    report('HOLD_PREPARED', dict(status=manifest['status'], prediction_count=len(records),
                               hold_response_arrays_decoded=0, tune_replays=tune_replays))


def score(out: Path) -> None:
    freeze, manifest = check_manifest(out)
    if (out / 'summary.json').exists():
        report('HOLD_RESULT_REUSE', json.loads((out / 'summary.json').read_text()))
        return
    # A source-level exclusive lock also prevents a fresh workflow run from rescoring this decision.
    lock_path = EXPERIMENT / 'adapter_only_hold_once_v05' / 'source-36081364056.scoring.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('x') as lock:
        json.dump(dict(output=str(out), freeze_sha256=sha(out / 'freeze_manifest.json'),
                       run_id=os.environ.get('GITHUB_RUN_ID'), started_unix=time.time()), lock)
        lock.flush(); os.fsync(lock.fileno())
    scoring = Path(freeze['inputs']['scoring']['path'])
    if sha(scoring) != freeze['inputs']['scoring']['sha256']:
        raise RuntimeError('scoring artifact changed')
    with np.load(out / 'prediction_axes_and_shift.npz', allow_pickle=False) as z:
        hold_axis, gene_axis = z['perts_hold'].copy(), z['response_gene_ids'].copy()
    # The only observed HOLD-response decoding in this workflow occurs here,
    # after every checkpoint, inference policy and complete prediction is immutable.
    with np.load(scoring, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['perts_hold'].astype(str), hold_axis)
        np.testing.assert_array_equal(z['response_gene_ids'].astype(str), gene_axis)
        truth_np = z['global_delta_hold'].copy()
    meta = json.loads(Path(freeze['inputs']['target_metadata']['path']).read_text())
    expected_truth_sha = meta['base_metadata']['scoring_array_sha256']['global_delta_hold']
    if typed_array_sha256(truth_np) != expected_truth_sha:
        raise RuntimeError('HOLD truth does not match the frozen target metadata')
    if truth_np.shape != (273, 5000) or not np.isfinite(truth_np).all():
        raise RuntimeError('invalid HOLD truth')
    device = torch.device('cuda')
    truth = torch.as_tensor(truth_np, device=device)
    rows, vectors = [], {arm: [] for arm in ARMS}
    max_numeric_error = 0.0
    for record in freeze['checkpoints']:
        seed, arm = record['seed'], record['arm']
        path = out / str(seed) / (arm + '_predictions.npz')
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['perts_hold'], hold_axis)
            np.testing.assert_array_equal(z['response_gene_ids'], gene_axis)
            pred_np = z['prediction'].copy()
        with torch.no_grad():
            score_vector = correlation(torch.as_tensor(pred_np, device=device), truth).cpu().numpy()
        # An independent float64 numerical calculation checks the metric, not a new candidate.
        a = pred_np.astype(np.float64); a -= a.mean(1, keepdims=True)
        b = truth_np.astype(np.float64); b -= b.mean(1, keepdims=True)
        numerical = (a*b).sum(1) / np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-8)
        discrepancy = float(np.max(np.abs(numerical-score_vector)))
        if discrepancy > 1e-6:
            raise RuntimeError('Pearson metric implementation mismatch')
        max_numeric_error = max(max_numeric_error, discrepancy)
        np.savez_compressed(out / str(seed) / (arm + '_hold_scores.npz'),
                            perts_hold=hold_axis, pearson_delta=score_vector)
        vectors[arm].append(score_vector.astype(np.float64))
        row = dict(seed=seed, arm=arm, tune_pd=record['selected_policy']['tune_pd'],
                   hold_pd=float(score_vector.mean()), selected_policy=record['selected_policy'])
        rows.append(row)
    aggregate = []
    for arm in ARMS:
        values = [r['hold_pd'] for r in rows if r['arm'] == arm]
        aggregate.append(dict(arm=arm, canonical_hold=values[0], mean_hold=float(np.mean(values)),
                              seed_std=float(np.std(values)), per_seed=values))
    rng = np.random.default_rng(freeze['bootstrap']['seed'])
    indices = rng.integers(0, len(hold_axis), size=(freeze['bootstrap']['samples'], len(hold_axis)))
    comparisons = []
    for candidate, reference in freeze['contrasts']:
        paired = np.stack(vectors[candidate]) - np.stack(vectors[reference])
        delta = paired.mean(0)
        comparisons.append(dict(candidate=candidate, reference=reference,
            canonical_delta=float(paired[0].mean()), mean_delta=float(delta.mean()),
            per_seed_delta=paired.mean(1).tolist(), median_perturbation_delta=float(np.median(delta)),
            fraction_perturbations_improved=float(np.mean(delta>0)),
            paired_perturbation_bootstrap_95pct=np.quantile(delta[indices].mean(1), [.025, .975]).tolist(),
            qualification='Conditional descriptive interval across these HOLD perturbations and frozen seeds; earlier developmental HOLD use is not accounted for.'))
    baseline = next(a for a in aggregate if a['arm'] == 'accepted_frozen_baseline')['canonical_hold']
    summary = dict(status='evaluated', run_id=os.environ.get('GITHUB_RUN_ID'),
        repository_commit=os.environ.get('GITHUB_SHA'), source_run='36081364056',
        primary_seed=123457, candidate='adapter_only', aggregate=aggregate, comparisons=comparisons, results=rows,
        hold_perturbations=273, response_genes=5000, hold_response_arrays_decoded=1,
        checkpoints_or_policies_selected_on_hold=0, optimizer_updates=0, promoted=False,
        canonical_accepted_reference=0.5728094577789307,
        canonical_accepted_reference_difference=baseline-0.5728094577789307,
        canonical_reference_parity_passed=abs(baseline-0.5728094577789307)<2e-5,
        metric_float32_vs_float64_max_abs=max_numeric_error,
        freeze_manifest_sha256=sha(out / 'freeze_manifest.json'),
        prediction_manifest_sha256=sha(out / 'prediction_manifest.json'),
        truth_array_sha256=typed_array_sha256(truth_np), frozen_before_scoring=True,
        qualification=freeze['qualification'], completed_unix=time.time())
    write_json(out / 'summary.json', summary)
    report('HOLD_FINAL', summary)


def verify(out: Path) -> None:
    freeze, manifest = check_manifest(out)
    validate_source()
    summary = json.loads((out / 'summary.json').read_text())
    for row in summary['results']:
        with np.load(out / str(row['seed']) / (row['arm'] + '_hold_scores.npz'), allow_pickle=False) as z:
            if abs(float(z['pearson_delta'].mean()) - row['hold_pd']) > 1e-8:
                raise RuntimeError('saved score vector mean mismatch')
    for row in summary['aggregate']:
        actual = [r['hold_pd'] for r in summary['results'] if r['arm'] == row['arm']]
        if actual != row['per_seed'] or float(np.mean(actual)) != row['mean_hold']:
            raise RuntimeError('saved aggregate mismatch')
    # Do not read the observed HOLD truth again. Verify immutable saved outputs.
    outputs = {str(p.relative_to(out)): sha(p) for p in out.rglob('*')
               if p.is_file() and p.suffix != '.log' and p.name != 'verified_receipt.json'}
    verified = dict(status='verified', source_run='36081364056', run_id=os.environ.get('GITHUB_RUN_ID'),
        script_sha256=sha(Path(__file__)), freeze_manifest_sha256=sha(out / 'freeze_manifest.json'),
        summary_sha256=sha(out / 'summary.json'), inputs=freeze['inputs'], outputs=outputs,
        prediction_files_verified=manifest['prediction_count'], saved_score_vectors_verified=len(summary['results']),
        hold_truth_reads_in_verification=0, training_updates=0, promotion=False,
        canonical_reference_parity_passed=summary['canonical_reference_parity_passed'],
        completed_prepare_log_sha256=sha(out / 'prepare.log'),
        completed_scoring_log_sha256=sha(out / 'scoring.log'), finished_unix=time.time())
    write_json(out / 'verified_receipt.json', verified)
    report('HOLD_VERIFIED', {k:v for k,v in verified.items() if k not in ('inputs', 'outputs')})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'score', 'verify'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    {'prepare': prepare, 'score': score, 'verify': verify}[args.phase](args.output)


if __name__ == '__main__':
    main()
