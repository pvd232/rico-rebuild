"""TUNE-only, no-training audit of the frozen DirectMIL response readout.

Label-informed oracles are diagnostics, not deployable predictors. The simplex
solver minimizes centered gene-space squared error; its Pearson is NOT an upper
bound. Only the enlarged decoder-and-shift span supplies a generous Pearson
bound. No model parameters are fitted or changed, and HOLD labels are forbidden.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

torch = None
EXP = Path('/home/machina/rico-controlstate-stopping-experiment')
CONTROL_SHA = '356be4720c87894b39bf1ad12e822bdd068cf961dee63561f8e5ccafe1e142b8'
ARMS = ('dense', 'sparse', 'sparse_adapert')
SEEDS = (123460, 123461, 123462)
ITERATIONS = 1000
RELATIVE_GAP_TOL = 1e-6


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def require_torch():
    global torch
    torch = importlib.import_module('torch')
    return torch


def center(value):
    return value - value.mean(dim=-1, keepdim=True)


def pearson_rows(prediction, truth):
    a, b = center(prediction), center(truth)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-8)


def simplex_project(value):
    """Euclidean row projection onto nonnegative weights summing to one."""
    ordered = value.sort(dim=1, descending=True).values
    cumulative = ordered.cumsum(1) - 1.
    divisor = torch.arange(1, value.shape[1] + 1, device=value.device, dtype=value.dtype)
    positive = ordered - cumulative / divisor[None, :] > 0
    rho = positive.sum(1).clamp_min(1)
    threshold = cumulative.gather(1, (rho - 1)[:, None]).squeeze(1) / rho
    return (value - threshold[:, None]).clamp_min(0)


def simplex_diagnostics(weights, donor, target, target_energy):
    residual = weights @ donor - target
    gradient = residual @ donor.T
    # On the simplex, min_v <gradient,v> is min_j gradient_j. This is a
    # certificate for the convex squared-error problem, not for Pearson.
    raw_gap = (weights * gradient).sum(1) - gradient.min(1).values
    gap = raw_gap.clamp_min(0)
    scale = target_energy.clamp_min(torch.finfo(weights.dtype).tiny)
    return {'objective_variable': .5 * residual.square().sum(1), 'fw_gap': gap,
            'fw_gap_raw': raw_gap, 'relative_fw_gap': gap / scale,
            'sum_error': (weights.sum(1) - 1).abs(), 'minimum_weight': weights.min(1).values}


def simplex_fista(donor, target, target_energy, initial=None, iterations=ITERATIONS, log=False):
    """Fixed-budget batched FISTA, retaining the best feasible row encountered.

    Centering donor coordinates leaves the simplex objective unchanged and
    removes the common-response mode from its Lipschitz constant. All numerical
    work remains on the input device; Python loops only over fixed iterations.
    """
    donor_mean = donor.mean(0)
    b, t = donor - donor_mean, target - donor_mean
    lipschitz = torch.linalg.eigvalsh(b.T @ b)[-1].clamp_min(0)
    n_queries, n_donors = target.shape[0], donor.shape[0]
    uniform = torch.full((n_queries, n_donors), 1. / n_donors, dtype=donor.dtype, device=donor.device)
    best = uniform.clone()
    best_objective = .5 * (best @ b - t).square().sum(1)
    if initial is not None:
        for proposed in initial:  # Model/seed loop, never a perturbation loop.
            candidate = simplex_project(proposed)
            objective = .5 * (candidate @ b - t).square().sum(1)
            improve = objective < best_objective
            best = torch.where(improve[:, None], candidate, best)
            best_objective = torch.minimum(best_objective, objective)
    initial_objective = best_objective.clone()
    if float(lipschitz) == 0:
        diagnostics = simplex_diagnostics(best, b, t, target_energy)
        return best, diagnostics, {'iterations': 0, 'zero_donor_variation': True,
                                  'lipschitz': 0., 'improvement_min': 0.}
    current, momentum, scalar = best.clone(), best.clone(), 1.
    history = []
    for iteration in range(1, iterations + 1):
        gradient = (momentum @ b - t) @ b.T
        updated = simplex_project(momentum - gradient / lipschitz)
        objective = .5 * (updated @ b - t).square().sum(1)
        improve = objective < best_objective
        best = torch.where(improve[:, None], updated, best)
        best_objective = torch.minimum(best_objective, objective)
        next_scalar = (1. + (1. + 4. * scalar * scalar) ** .5) / 2.
        momentum = updated + ((scalar - 1.) / next_scalar) * (updated - current)
        current, scalar = updated, next_scalar
        if log and iteration in (1, 100, 250, 500, 750, iterations):
            diagnostics = simplex_diagnostics(best, b, t, target_energy)
            row = {'iteration': iteration, 'variable_objective_mean': float(best_objective.mean()),
                   'relative_FW_gap_mean': float(diagnostics['relative_fw_gap'].mean()),
                   'relative_FW_gap_max': float(diagnostics['relative_fw_gap'].max())}
            history.append(row)
            print('HEADROOM_FISTA', json.dumps(row), flush=True)
    diagnostics = simplex_diagnostics(best, b, t, target_energy)
    return best, diagnostics, {'iterations': iterations, 'zero_donor_variation': False,
                              'lipschitz': float(lipschitz), 'history': history,
                              'improvement_min': float((initial_objective - best_objective).min())}


def geometry(memory, decoder, shift, truth):
    """Thin float64 SVD and exact low-dimensional centered-gene coordinates."""
    dc = decoder - decoder.mean(0, keepdim=True)
    q_all, singular, vh = torch.linalg.svd(dc, full_matrices=False)
    tolerance = torch.finfo(decoder.dtype).eps * max(dc.shape) * singular[0]
    retained = singular > tolerance
    q, sigma, v = q_all[:, retained], singular[retained], vh[retained].T
    if q.shape[1] == 0:
        raise RuntimeError('Decoder has no numerically resolved centered response direction')
    yc, sc = center(truth), center(shift)
    residual_target = yc - sc
    target = residual_target @ q
    donor = memory @ (v * sigma[None, :])
    free_coeff = (target / sigma[None, :]) @ v.T
    free_prediction = free_coeff @ decoder.T + shift
    orthogonal_residual = residual_target - target @ q.T
    # Use EVERY thin-U column for the generous span bound, even a discarded
    # tiny mode. A numerical-rank cutoff must not make a purported upper bound
    # smaller by deleting representable directions. Extra U directions loosen
    # the bound harmlessly. Add each perturbation's fixed shift to that span.
    shift_perp = sc - (sc @ q_all) @ q_all.T
    shift_perp = shift_perp - (shift_perp @ q_all) @ q_all.T
    shift_perp_norm2 = shift_perp.square().sum(1)
    projection_energy = (yc @ q_all).square().sum(1)
    additional = (yc * shift_perp).sum(1).square() / shift_perp_norm2.clamp_min(torch.finfo(decoder.dtype).tiny)
    additional = torch.where(shift_perp_norm2 > 0, additional, torch.zeros_like(additional))
    truth_energy = yc.square().sum(1)
    bound = ((projection_energy + additional).clamp_min(0) / truth_energy.clamp_min(torch.finfo(decoder.dtype).tiny)).clamp(0, 1).sqrt()
    bound = torch.where(truth_energy > 0, bound, torch.zeros_like(bound))
    reconstruction = (q_all * singular[None, :]) @ vh
    audit = {'numerical_rank': int(retained.sum()), 'decoder_columns': int(decoder.shape[1]),
             'full_thin_U_columns_for_bound': int(q_all.shape[1]),
             'rank_tolerance': float(tolerance), 'singular_max': float(singular.max()),
             'singular_min': float(singular.min()),
             'svd_reconstruction_relative_frobenius_error': float((reconstruction - dc).norm() / dc.norm().clamp_min(1e-30)),
             'U_orthogonality_max_error': float((q_all.T @ q_all - torch.eye(q_all.shape[1], device=q_all.device, dtype=q_all.dtype)).abs().max()),
             'zero_centered_truth_rows': int((truth_energy == 0).sum()),
             'discarded_modes_affect_MSE_oracles': bool((~retained).any()),
             'bound_uses_full_thin_U_not_rank_truncation': True}
    return {'donor': donor, 'target': target, 'free_coefficients': free_coeff,
            'free_prediction': free_prediction, 'bound': bound,
            'target_energy': .5 * residual_target.square().sum(1),
            'constant_objective': .5 * orthogonal_residual.square().sum(1),
            'q': q, 'audit': audit}


def self_test():
    require_torch()
    dtype = torch.float64
    q = torch.tensor([1., -1., 0.], dtype=dtype) / 2 ** .5
    r = torch.tensor([1., 1., -2.], dtype=dtype) / 6 ** .5
    decoder = q[:, None]
    memory = torch.tensor([[-1.], [1.]], dtype=dtype)
    truth = torch.stack((2 * q, .25 * q, 2 * q + r))
    shift = torch.zeros_like(truth)
    g = geometry(memory, decoder, shift, truth)
    weights, diag, _ = simplex_fista(g['donor'], g['target'], g['target_energy'], iterations=200)
    coefficient = weights @ memory
    torch.testing.assert_close(coefficient[:, 0], torch.tensor([1., .25, 1.], dtype=dtype), rtol=0, atol=1e-9)
    torch.testing.assert_close(g['free_coefficients'][:, 0], torch.tensor([2., .25, 2.], dtype=dtype), rtol=0, atol=1e-12)
    torch.testing.assert_close(g['bound'], torch.tensor([1., 1., 2 / 5 ** .5], dtype=dtype), rtol=0, atol=1e-12)
    assert float(diag['sum_error'].max()) < 1e-12 and float(diag['minimum_weight'].min()) >= 0
    assert float(diag['relative_fw_gap'].max()) < 1e-10
    # A fixed shift makes MSE-optimal coefficients differ from Pearson-optimal
    # coefficients: truth=2q+3r, fixed shift=r, free-MSE coefficient=2, but
    # coefficient=2/3 is exactly direction-aligned and inside the donor hull.
    shifted_truth, shifted = (2 * q + 3 * r)[None], r[None]
    shifted_g = geometry(memory, decoder, shifted, shifted_truth)
    mse_pd = pearson_rows(shifted_g['free_prediction'], shifted_truth)
    better_direction = pearson_rows(((2 / 3) * q + r)[None], shifted_truth)
    assert float(mse_pd) < .9 and float(better_direction) > .999999
    assert float(shifted_g['bound']) > .999999999
    projected = simplex_project(torch.tensor([[2., -3., .5], [-1., -1., -1.]], dtype=dtype))
    torch.testing.assert_close(projected.sum(1), torch.ones(2, dtype=dtype), rtol=0, atol=1e-12)
    assert float(projected.min()) >= 0
    rank_deficient = geometry(torch.cat((memory, memory), 1), torch.cat((decoder, decoder), 1), shift, truth)
    assert rank_deficient['audit']['numerical_rank'] == 1
    assert rank_deficient['audit']['full_thin_U_columns_for_bound'] == 2
    assert bool(torch.all(rank_deficient['bound'] + 1e-10 >= g['bound']))
    result = {'passed': True, 'device': 'cpu', 'analytic_hull_and_unrestricted_coefficients': True,
              'analytic_decoder_span_bound': True, 'simplex_feasibility': True,
              'FW_gap_at_known_optimum': True, 'fixed_shift_MSE_Pearson_distinction': True,
              'rank_deficient_bound_is_generous': True}
    print('HEADROOM_CPU_SELF_TEST', json.dumps(result), flush=True)
    return result


@contextmanager
def reject_hold_labels():
    """The pinned loader reads unlabeled HOLD inputs, never HOLD responses."""
    cls = np.lib.npyio.NpzFile
    original = cls.__getitem__
    accesses = []
    def guarded(instance, key):
        label_terms = ('global_delta', 'matched_delta', 'coefficient_target', 'truth', 'response_target')
        if 'hold' in str(key).lower() and any(term in str(key).lower() for term in label_terms):
            raise RuntimeError('HOLD response access forbidden in this audit: ' + str(key))
        accesses.append({'file': str(instance.zip.filename), 'member': str(key)})
        return original(instance, key)
    cls.__getitem__ = guarded
    try:
        yield accesses
    finally:
        cls.__getitem__ = original


def prepare(args):
    require_torch()
    control = importlib.import_module('rico.experiments.archive.direct_mil_control64_panel')
    if sha(control.__file__) != CONTROL_SHA:
        raise RuntimeError('Pinned control.prepare implementation changed')
    if platform.node() != 'mantra-rico-l4-regular-2':
        raise RuntimeError('Dedicated L4 host required')
    with reject_hold_labels() as accesses:
        by_arm, probabilities, _ = control.prepare(args)
        data = by_arm['baseline']
        with np.load(data['scoring'], allow_pickle=False) as source:
            gene_ids = source['response_gene_ids'].astype(str)
        with np.load(args.stack / 'response_target_bundle.npz', allow_pickle=False) as source:
            np.testing.assert_array_equal(source['response_gene_ids'].astype(str), gene_ids)
    # The source loader preserves its historical full input contract. Discard
    # unlabeled HOLD features/probabilities/shifts immediately; no HOLD results
    # or response arrays are opened by this script.
    device = data['device']
    answer = {'memory': data['memory'].double(),
              'decoder': torch.as_tensor(data['decoder'], device=device, dtype=torch.float64),
              'shift': torch.as_tensor(data['shifts']['tune'], device=device, dtype=torch.float64),
              'truth': torch.as_tensor(data['truth_tune'], device=device, dtype=torch.float64),
              'keys': data['keys'], 'perts': data['perts']['tune'], 'fit_perts': data['perts']['fit'],
              'gene_ids': gene_ids, 'hashes': dict(data['hashes']), 'loader_accesses': accesses,
              'panel': control.panel, 'device': device, 'provenance_roles': data['provenance_roles']}
    answer['hashes'][str(Path(__file__).resolve())] = sha(__file__)
    if answer['decoder'].shape != (len(gene_ids), answer['memory'].shape[1]):
        raise RuntimeError('Decoder/gene-axis mismatch')
    if answer['truth'].shape != answer['shift'].shape or answer['truth'].shape != (len(answer['perts']), len(gene_ids)):
        raise RuntimeError('TUNE axes mismatch')
    del data, by_arm, probabilities
    return answer


def quantiles(value):
    return torch.quantile(value.double(), torch.tensor([0., .5, .9, 1.], device=value.device, dtype=torch.float64)).cpu().tolist()


def checked_member(path, manifest, hashes):
    expected = manifest['outputs_sha256'].get(str(path))
    if expected is None or sha(path) != expected:
        raise RuntimeError('Candidate output absent or differs from manifest: ' + str(path))
    hashes[str(path)] = expected


def load_actual(args, data):
    """Read only hash-verified selected FIT representations and TUNE outputs."""
    if args.candidate is None:
        return [], [], {}, {'available': False}
    root = args.candidate
    manifest_path, freeze_path = root / 'manifest.json', root / 'tune_freeze.json'
    if not manifest_path.exists() or not freeze_path.exists():
        raise RuntimeError('Completed candidate manifest and TUNE freeze required')
    manifest = json.loads(manifest_path.read_text())
    checked_member(freeze_path, manifest, data['hashes'])
    data['hashes'][str(manifest_path)] = sha(manifest_path)
    for role in ('response', 'control', 'teacher', 'scoring'):
        expected = data['provenance_roles'][role]['sha256']
        basename = Path(data['provenance_roles'][role]['path']).name
        matched = [digest for p, digest in manifest['files_sha256'].items() if Path(p).name == basename]
        if len(matched) != 1 or matched[0] != expected:
            raise RuntimeError('Candidate input provenance mismatch: ' + role)
    freeze = json.loads(freeze_path.read_text())
    if set(freeze['epochs']) != set(ARMS):
        raise RuntimeError('Unexpected candidate arms')
    weights, records, arrays = [], [], {}
    metric_by_arm = {arm: [] for arm in ARMS}
    for arm in ARMS:
        epoch = int(freeze['epochs'][arm])
        for seed in SEEDS:
            folder = root / 'runs' / arm / str(seed) / str(epoch)
            tune_path, fit_path = folder / 'tune.npz', folder / 'fit.npz'
            checked_member(tune_path, manifest, data['hashes'])
            checked_member(fit_path, manifest, data['hashes'])
            with np.load(tune_path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['perts'].astype(str), data['perts'])
                coefficient = torch.as_tensor(saved['coefficients'], device=data['device'], dtype=torch.float64)
                prediction = torch.as_tensor(saved['gene_delta'], device=data['device'], dtype=torch.float64)
                query = torch.as_tensor(saved['student_query'], device=data['device'], dtype=torch.float32)
                z = torch.as_tensor(saved['identity_z'], device=data['device'], dtype=torch.float32)
            with np.load(fit_path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['perts'].astype(str), data['fit_perts'])
                fit_z = torch.as_tensor(saved['identity_z'], device=data['device'], dtype=torch.float32)
            logits = data['panel'].retrieval_logits(query, z, fit_z, data['keys'])
            weight = logits.softmax(1).double()
            coefficient_error = float((weight @ data['memory'] - coefficient).abs().max())
            decode_error = float((coefficient @ data['decoder'].T + data['shift'] - prediction).abs().max())
            if coefficient_error > 2e-5 or decode_error > 2e-5:
                raise RuntimeError(f'Candidate response replay mismatch: {arm}/{seed}: {coefficient_error}/{decode_error}')
            if not torch.isfinite(prediction).all():
                raise RuntimeError('Nonfinite actual TUNE prediction')
            row_scores = pearson_rows(prediction, data['truth'])
            metric_by_arm[arm].append(float(row_scores.mean()))
            name = arm + '_' + str(seed)
            arrays['actual_' + name + '_pearson_rows'] = row_scores
            records.append({'arm': arm, 'seed': seed, 'epoch': epoch,
                            'tune_PearsonDelta': float(row_scores.mean()),
                            'centered_gene_MSE': float((center(prediction) - center(data['truth'])).square().mean()),
                            'coefficient_replay_max_absolute_error': coefficient_error,
                            'decode_replay_max_absolute_error': decode_error})
            weights.append(weight)
    aggregate = {arm: {'mean_TUNE': float(np.mean(values)), 'sample_sd': float(np.std(values, ddof=1))}
                 for arm, values in metric_by_arm.items()}
    for arm in ARMS:
        if abs(aggregate[arm]['mean_TUNE'] - float(freeze['mean_TUNE'][arm])) > 1e-8:
            raise RuntimeError('Selected TUNE metric does not reproduce freeze: ' + arm)
    return weights, records, arrays, {'available': True, 'candidate': str(root),
                                     'candidate_github_sha': manifest.get('github_sha'),
                                     'selected_arm': freeze['selected_arm'], 'epochs': freeze['epochs'],
                                     'aggregate': aggregate}


def mathematical_checks(arrays, data, g, actual_arrays=None):
    weights = arrays['simplex_weights']
    coefficient = weights @ data['memory']
    prediction = coefficient @ data['decoder'].T + data['shift']
    centered_residual = center(prediction) - center(data['truth'])
    donor_mean = g['donor'].mean(0)
    diagnostics = simplex_diagnostics(weights, g['donor'] - donor_mean,
                                      g['target'] - donor_mean, g['target_energy'])
    errors = {
        'simplex_sum_max_error': float(diagnostics['sum_error'].max()),
        'simplex_minimum_weight': float(weights.min()),
        'simplex_coefficient_max_error': float((coefficient - arrays['simplex_coefficients']).abs().max()),
        'simplex_prediction_max_error': float((prediction - arrays['simplex_gene_delta']).abs().max()),
        'simplex_pearson_max_error': float((pearson_rows(prediction, data['truth']) - arrays['simplex_pearson_rows']).abs().max()),
        'simplex_FW_gap_max_error': float((diagnostics['fw_gap'] - arrays['simplex_FW_gap']).abs().max()),
        'simplex_relative_FW_gap_max_error': float((diagnostics['relative_fw_gap'] - arrays['simplex_relative_FW_gap']).abs().max()),
        'simplex_squared_error_max_error': float((centered_residual.square().sum(1) - arrays['simplex_centered_squared_error']).abs().max()),
        'free_coefficient_max_error': float((g['free_coefficients'] - arrays['free_coefficients']).abs().max()),
        'free_prediction_max_error': float((g['free_prediction'] - arrays['free_gene_delta']).abs().max()),
        'free_pearson_max_error': float((pearson_rows(g['free_prediction'], data['truth']) - arrays['free_pearson_rows']).abs().max()),
        'free_squared_error_max_error': float(((center(g['free_prediction']) - center(data['truth'])).square().sum(1) - arrays['free_centered_squared_error']).abs().max()),
        'uniform_pearson_max_error': float((pearson_rows(data['memory'].mean(0, keepdim=True) @ data['decoder'].T + data['shift'], data['truth']) - arrays['uniform_pearson_rows']).abs().max()),
        'bound_max_error': float((g['bound'] - arrays['generous_Pearson_bound']).abs().max()),
        'objective_reduction_max_error': float((.5 * centered_residual.square().sum(1) - diagnostics['objective_variable'] - g['constant_objective']).abs().max()),
    }
    for name, error in errors.items():
        if name == 'simplex_minimum_weight':
            if error < -1e-12:
                raise RuntimeError('Negative simplex weight')
        elif error > (1e-7 if name == 'objective_reduction_max_error' else 1e-8):
            raise RuntimeError('Saved mathematical check failed: ' + name + '=' + str(error))
    for name, value in arrays.items():
        if not torch.isfinite(value).all():
            raise RuntimeError('Nonfinite saved numerical array: ' + name)
    for name in ('simplex_pearson_rows', 'free_pearson_rows'):
        if torch.any(arrays[name] > g['bound'] + 1e-7):
            raise RuntimeError('Oracle exceeds generous numerical span bound: ' + name)
    if torch.any(arrays['free_centered_squared_error'] > arrays['simplex_centered_squared_error'] + 1e-7):
        raise RuntimeError('Unrestricted centered-MSE projection is worse than a feasible simplex solution')
    for name, value in (actual_arrays or {}).items():
        if torch.any(value > g['bound'] + 1e-7):
            raise RuntimeError('Actual prediction exceeds generous numerical span bound: ' + name)
        if name not in arrays or not torch.allclose(arrays[name], value, rtol=0, atol=1e-9):
            raise RuntimeError('Actual saved TUNE calculation differs: ' + name)
    return errors


def run(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise RuntimeError('Fresh output directory required')
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / 'self_test.json', self_test())
    started = time.monotonic()
    data = prepare(args)
    initial, records, actual_arrays, candidate = load_actual(args, data)
    g = geometry(data['memory'], data['decoder'], data['shift'], data['truth'])
    with torch.no_grad():
        weights, diagnostics, solver = simplex_fista(g['donor'], g['target'], g['target_energy'], initial=initial, log=True)
        coefficient = weights @ data['memory']
        prediction = coefficient @ data['decoder'].T + data['shift']
        uniform = data['memory'].mean(0, keepdim=True) @ data['decoder'].T + data['shift']
        arrays = {'simplex_weights': weights, 'simplex_coefficients': coefficient, 'simplex_gene_delta': prediction,
                  'simplex_pearson_rows': pearson_rows(prediction, data['truth']),
                  'simplex_FW_gap': diagnostics['fw_gap'], 'simplex_relative_FW_gap': diagnostics['relative_fw_gap'],
                  'simplex_centered_squared_error': (center(prediction) - center(data['truth'])).square().sum(1),
                  'free_coefficients': g['free_coefficients'], 'free_gene_delta': g['free_prediction'],
                  'free_pearson_rows': pearson_rows(g['free_prediction'], data['truth']),
                  'free_centered_squared_error': (center(g['free_prediction']) - center(data['truth'])).square().sum(1),
                  'uniform_pearson_rows': pearson_rows(uniform, data['truth']),
                  'generous_Pearson_bound': g['bound'], **actual_arrays}
        checks = mathematical_checks(arrays, data, g, actual_arrays)
        output = args.out / 'oracle_tune.npz'
        np.savez_compressed(output, perts_tune=data['perts'], fit_perts=data['fit_perts'],
                            response_gene_ids=data['gene_ids'], **{k: v.cpu().numpy() for k, v in arrays.items()})
    convergence = {'relative_gap_tolerance': RELATIVE_GAP_TOL,
                   'rows_converged': int((diagnostics['relative_fw_gap'] <= RELATIVE_GAP_TOL).sum()),
                   'rows_total': len(data['perts']), 'relative_FW_gap_quantiles_min_median_p90_max': quantiles(diagnostics['relative_fw_gap']),
                   'absolute_FW_gap_quantiles_min_median_p90_max': quantiles(diagnostics['fw_gap']),
                   'all_rows_converged': bool(torch.all(diagnostics['relative_fw_gap'] <= RELATIVE_GAP_TOL)),
                   'gap_denominator': '0.5 * ||center(TUNE_truth - fixed_shift)||^2',
                   'claim': 'best found feasible centered-MSE mixture; certified gap reported per row; not a Pearson bound'}
    summary = {'schema': 'rico.direct-mil.tune-readout-headroom.v1', 'new_student_fits': 0,
               'split': 'TUNE only', 'hold_response_arrays_opened': False,
               'unlabeled_HOLD_inputs_read_by_pinned_loader': True,
               'candidate': candidate, 'actual_models': records, 'geometry': g['audit'],
               'oracle_metrics': {name: float(arrays[name].mean()) for name in
                    ('simplex_pearson_rows', 'free_pearson_rows', 'uniform_pearson_rows', 'generous_Pearson_bound')},
               'oracle_centered_gene_MSE': {'simplex': float(arrays['simplex_centered_squared_error'].mean() / len(data['gene_ids'])),
                                           'unrestricted_coefficients': float(arrays['free_centered_squared_error'].mean() / len(data['gene_ids']))},
               'solver': solver, 'convergence': convergence, 'mathematical_checks': checks,
               'seconds': time.monotonic() - started,
               'interpretation': ['Oracles use TUNE labels and are not deployable models.',
                                  'The two MSE-oracle Pearson values are achievable diagnostics, not Pearson ceilings.',
                                  'The full-thin-U-plus-fixed-shift projection is a generous Pearson upper bound, subject to numerical tolerance.',
                                  'If numerical decoder modes were discarded, the MSE oracles describe that explicitly retained subspace.',
                                  'No claim about HOLD, model promotion or reaching0.62 is made.']}
    write_json(args.out / 'summary.json', summary)
    write_json(args.out / 'loader_access_audit.json', {'hold_labels_opened': False, 'member_accesses': data['loader_accesses']})
    outputs = {str(p): sha(p) for p in args.out.rglob('*') if p.is_file()}
    write_json(args.out / 'manifest.json', {'files_sha256': data['hashes'], 'outputs_sha256': outputs,
               'host': platform.node(), 'github_sha': os.environ.get('GITHUB_SHA'),
               'run_id': os.environ.get('GITHUB_RUN_ID'), 'torch': torch.__version__,
               'gpu': torch.cuda.get_device_name(), 'new_student_fits': 0})
    print('HEADROOM_FINAL', json.dumps(summary), flush=True)


def verify(args):
    data = prepare(args)
    manifest = json.loads((args.out / 'manifest.json').read_text())
    for path, expected in {**manifest['files_sha256'], **manifest['outputs_sha256']}.items():
        if sha(path) != expected:
            raise RuntimeError('Hash verification failed: ' + path)
    _, records, actual_arrays, _ = load_actual(args, data)
    with np.load(args.out / 'oracle_tune.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['perts_tune'].astype(str), data['perts'])
        np.testing.assert_array_equal(saved['fit_perts'].astype(str), data['fit_perts'])
        np.testing.assert_array_equal(saved['response_gene_ids'].astype(str), data['gene_ids'])
        arrays = {k: torch.as_tensor(saved[k], device=data['device'], dtype=torch.float64)
                  for k in saved.files if k not in ('perts_tune', 'fit_perts', 'response_gene_ids')}
    g = geometry(data['memory'], data['decoder'], data['shift'], data['truth'])
    checks = mathematical_checks(arrays, data, g, actual_arrays)
    summary = json.loads((args.out / 'summary.json').read_text())
    for name, expected in summary['oracle_metrics'].items():
        if abs(float(arrays[name].mean()) - expected) > 1e-10:
            raise RuntimeError('Summary metric differs from saved arrays: ' + name)
    if len(records) != len(summary['actual_models']):
        raise RuntimeError('Actual comparison count changed')
    result = {'verified': True, 'host': platform.node(), 'gpu': torch.cuda.get_device_name(),
              'new_student_fits': 0, 'HOLD_response_arrays_opened': False,
              'scope': 'input/output hashes, axes, finite values, simplex feasibility, decoded predictions, Pearson and FW-gap calculations; not optimality unless recorded gap converged',
              'mathematical_checks': checks, 'github_sha': os.environ.get('GITHUB_SHA')}
    write_json(args.out / 'runner_verification.json', result)
    print('HEADROOM_VERIFIED', json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--original', type=Path, default=EXP / 'unified_encoder_panel/36160635802-1')
    parser.add_argument('--cache', type=Path, default=EXP / 'targeted_architecture_audit/36146908076-1')
    parser.add_argument('--stack', type=Path, default=EXP / 'direct_mil_1500_clean_recovery/stack')
    parser.add_argument('--freeze', type=Path, default=Path('configs/frozen_direct_mil_1500_clean_2026-09-25.json'))
    parser.add_argument('--candidate', type=Path, default=EXP / 'sparse_hetero_panel/36174478400-1')
    parser.add_argument('--no-candidate', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if args.no_candidate:
        args.candidate = None
    if args.out is None:
        parser.error('--out is required')
    if args.verify:
        verify(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
