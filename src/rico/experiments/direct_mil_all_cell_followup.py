"""Matched all-cell normalization and FIT attention diagnostics; no new response frame."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

import numpy as np
import torch

from rico.experiments import direct_mil_teacher_input_probes as p

c, t, f, d = p.c, p.t, p.f, p.d
VARIANT = 'all_cells_fit_normalized'


def build_normalizer(out):
    """Only re-center/re-scale the saved all-cell tensor, including every valid FIT cell."""
    old = c.load(out/'inputs/all_cells.npz')
    cells = c.load(out/'cells/full_FIT_cells.npz')
    mask = old['masks']
    selected = old['indices'][mask]
    np.testing.assert_array_equal(np.sort(selected), np.arange(len(cells['cell_ids'])))
    assert len(selected) == 202537
    valid = old['new_bags'][mask].astype(np.float64)
    center = valid.mean(0, keepdims=True)
    scale = np.maximum(valid.std(0, keepdims=True), 1e-6)
    normalized = ((valid-center)/scale).astype(np.float32)
    raw_mean = old['mean']+old['std']*center
    raw_std = old['std']*scale
    raw = cells['residual64'][selected].astype(np.float64)
    direct = ((raw-raw.mean(0, keepdims=True))/np.maximum(raw.std(0, keepdims=True), 1e-6)).astype(np.float32)
    error = float(abs(normalized-direct).max())
    assert error < 1e-5, error
    path = out/'inputs'/(VARIANT+'.npz')
    if path.exists():
        new = c.load(path)
        np.testing.assert_array_equal(new['indices'], old['indices'])
        np.testing.assert_array_equal(new['masks'], mask)
        np.testing.assert_array_equal(new['new_bags'][mask], normalized)
        assert not np.any(new['new_bags'][~mask])
    else:
        bags = np.zeros_like(old['new_bags'])
        bags[mask] = normalized
        new = {**old, 'new_bags': bags, 'mean': raw_mean, 'std': raw_std,
               'center_in_saved_all_cell_coordinates': center,
               'scale_in_saved_all_cell_coordinates': scale}
        c.save(path, **new)
    base = c.load(out/'active/aligned_teacher_inputs.npz')
    first, second = p.initialize_teacher(old, base), p.initialize_teacher(new, base)
    for name, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[name]), name
    receipt = {
        'source_input_sha256': c.base.sha(out/'inputs/all_cells.npz'),
        'normalized_input_sha256': c.base.sha(path), 'all_valid_FIT_cells': len(selected),
        'each_FIT_cell_used_exactly_once': True, 'same_cell_ids_order_and_masks': True,
        'padding_excluded_and_kept_zero': True, 'normalization_only_change': True,
        'construction': 'Affine normalization of saved all-cell inputs; float64 valid-cell moments, float32 outputs. Checked against direct raw64 all-FIT normalization.',
        'maximum_error_vs_direct_raw64_all_FIT_normalization': error,
        'maximum_abs_old_valid_mean': float(abs(center).max()),
        'old_valid_std': p.stats(scale.ravel()),
        'maximum_abs_new_valid_mean': float(abs(normalized.astype(np.float64).mean(0)).max()),
        'maximum_abs_new_valid_std_minus_one': float(abs(normalized.astype(np.float64).std(0)-1).max()),
        'initialization': 'Identical seeded parameter tensors; first layer is not reparameterized to cancel the input normalization.',
        'all_initial_parameters_bit_exact_between_arms': True,
        'FIT_only_parameter_fitting': True, 'targets_identity_decoder_losses_and_schedule_unchanged': True,
    }
    c.write(out/'all_cell_normalization.json', receipt)
    print('ALL_FIT_NORMALIZATION', receipt, flush=True)
    del first, second, old, new, cells, valid, raw, direct, normalized
    gc.collect(); torch.cuda.empty_cache()


def prepare(args):
    assert os.environ.get('SOURCE_RUN', '').strip(), 'Reuse a verified completed teacher-probe run.'
    p.prepare(args)
    build_normalizer(args.out)
    protocol = c.panel.read_json(args.out/'protocol.json')
    protocol.update({
        'followup': 'Attention on added cells and all-valid-FIT normalization of all-cell teacher.',
        'matched_comparison': 'Saved all_cells teacher and newly trained all_cells_fit_normalized teacher; only cell-input normalization differs.',
        'diagnostic_population': 'FIT only. Added means absent from the original deterministic192 bag, distinct from restored-versus-retained population.',
        'attention_caveat': 'Pooling weights are descriptive; self-attention also mixes cells. Original192 counterfactual changes context and measures key sensitivity, not biological causality.',
        'confirmation': 'Canonical seed first. Confirm a gain with all3 fixed student seeds; teacher seed remains123460.',
    })
    c.write(args.out/'protocol.json', protocol)


def ranges(mask, cap):
    start = 0
    while start < len(mask):
        stop = min(start+256, len(mask))
        end = int(mask[start:stop].sum(1).max()) if cap > 192 else cap
        while cap > 192 and (stop-start)*4*end*end > 64_000_000:
            stop = start+max(1, (stop-start)//2)
            end = int(mask[start:stop].sum(1).max())
        yield start, stop, end
        start = stop


def attention(args):
    base = c.load(args.out/'active/aligned_teacher_inputs.npz')
    original = c.load(args.out/'inputs/baseline.npz')
    # This index map is independent of normalization and contains every FIT cell.
    full = c.load(args.out/'inputs/all_cells.npz')
    full_indices, full_mask = full['indices'], full['masks']
    del full
    identity = torch.as_tensor(c.load(args.out/'active/identities'/f.MODE/'identity.npz')['identity_fit'], device='cuda')
    report_path = args.out/'FIT_added_cell_attention.json'
    report = c.panel.read_json(report_path) if report_path.exists() else {
        'FIT_only': True, 'added_cell_definition': 'Cell ID absent from that perturbation original192 bag.',
        'pooling_attention_is_not_causal_attribution': True,
        'original192_counterfactual': 'Same trained teacher and its own normalization; remove added cells, recompute full self-attention and pooling. No retraining.',
        'variants': {},
    }
    for variant in args.variants.split(','):
        folder = args.out/'variants'/variant
        inp = c.load(args.out/'inputs'/(variant+'.npz'))
        model = p.initialize_teacher(inp, base)
        model.load_state_dict(torch.load(folder/'teacher.pt', map_location='cuda', weights_only=True)['state_dict'])
        model.eval()
        expected = c.load(folder/'keys.npz')['keys']
        added = np.zeros_like(inp['masks'])
        missing, shared = [], []
        for j in range(len(identity)):
            old_ids = original['indices'][j, original['masks'][j]]
            ids = inp['indices'][j, inp['masks'][j]]
            intersection = np.isin(ids, old_ids)
            added[j, :len(ids)] = ~intersection
            shared.append(int(intersection.sum()))
            missing.append(len(old_ids)-int(intersection.sum()))
        bag = torch.as_tensor(inp['new_bags'], device='cuda')
        mask = torch.as_tensor(inp['masks'], device='cuda')
        captured, keys, preds, rows = [], [], [], []
        hook = model.attn_w.register_forward_hook(lambda module, inputs, output: captured.append(output.detach().squeeze(-1)))
        try:
            with torch.no_grad():
                for start, stop, end in ranges(inp['masks'], bag.shape[1]):
                    key, pred = model(identity[start:stop], bag[start:stop, :end], mask[start:stop, :end])
                    weights = torch.softmax(captured.pop().masked_fill(~mask[start:stop, :end], -1e9), 1)
                    new_mass = (weights*torch.as_tensor(added[start:stop, :end], device='cuda')).sum(1)
                    eff = 1./weights.square().sum(1)
                    top = weights.max(1).values
                    keys.append(key.cpu().numpy()); preds.append(pred.cpu().numpy())
                    rows.extend(zip(new_mass.cpu().tolist(), eff.cpu().tolist(), top.cpu().tolist()))
        finally:
            hook.remove()
        keys, preds, rows = np.concatenate(keys), np.concatenate(preds), np.asarray(rows)
        np.testing.assert_array_equal(keys, expected)
        del bag, mask
        counts = inp['masks'].sum(1)
        added_counts = added.sum(1)
        affected = base['counts'] > 192
        share = added_counts/counts
        full_variant = 'all_cells' if variant == 'cap384' else variant
        source = c.load(args.out/'inputs'/(full_variant+'.npz')) if variant == 'cap384' else inp
        np.testing.assert_array_equal(source['indices'], full_indices)
        np.testing.assert_array_equal(source['masks'], full_mask)
        subset = np.zeros_like(original['new_bags'])
        for j in range(len(identity)):
            positions = {int(ix): k for k, ix in enumerate(full_indices[j]) if ix >= 0}
            old_ids = original['indices'][j, original['masks'][j]]
            subset[j, :len(old_ids)] = source['new_bags'][j, [positions[int(ix)] for ix in old_ids]]
        # cap384 and all_cells share exactly the same saved normalizer.
        if variant == 'cap384':
            np.testing.assert_array_equal(inp['mean'], source['mean'])
            np.testing.assert_array_equal(inp['std'], source['std'])
        subset_bag = torch.as_tensor(subset, device='cuda')
        subset_mask = torch.as_tensor(original['masks'], device='cuda')
        sub_keys, sub_preds = [], []
        with torch.no_grad():
            for start, stop, end in ranges(original['masks'], 192):
                key, pred = model(identity[start:stop], subset_bag[start:stop], subset_mask[start:stop])
                sub_keys.append(key.cpu().numpy()); sub_preds.append(pred.cpu().numpy())
        sub_keys, sub_preds = np.concatenate(sub_keys), np.concatenate(sub_preds)
        cosine = np.sum(keys.astype(np.float64)*sub_keys, 1)/(np.linalg.norm(keys.astype(np.float64), axis=1)*np.linalg.norm(sub_keys.astype(np.float64), axis=1))
        pred_rmse = np.sqrt(np.mean((preds.astype(np.float64)-sub_preds)**2, 1))
        unaffected = ~affected
        # Batch shapes differ, so allow only floating point kernel roundoff here.
        unchanged_error = float(abs(keys[unaffected]-sub_keys[unaffected]).max())
        assert unchanged_error < 1e-5, unchanged_error
        per_pert = []
        for j, pert in enumerate(base['perts_fit']):
            per_pert.append({'perturbation': str(pert), 'full_count': int(base['counts'][j]),
                             'bag_count': int(counts[j]), 'added_count': int(added_counts[j]),
                             'original192_cells_missing_from_bag': int(missing[j]),
                             'added_count_fraction': float(share[j]), 'added_attention_mass': float(rows[j, 0]),
                             'effective_cells_simpson': float(rows[j, 1]), 'top1_attention_mass': float(rows[j, 2]),
                             'key_cosine_vs_original192': float(cosine[j]),
                             'head_standardized_RMSE_change_vs_original192': float(pred_rmse[j])})
        result = {
            'teacher_checkpoint_sha256': c.base.sha(folder/'teacher.pt'),
            'input_sha256': c.base.sha(args.out/'inputs'/(variant+'.npz')),
            'hooked_teacher_keys_bit_exact': True, 'sampled_cells': int(counts.sum()),
            'added_cells': int(added_counts.sum()), 'original192_cells_missing': int(sum(missing)),
            'affected_perturbations': int(affected.sum()),
            'unchanged_bag_key_max_error': unchanged_error,
            'affected_perts': {
                'added_count_fraction': p.stats(share[affected]),
                'added_attention_mass': p.stats(rows[affected, 0]),
                'added_attention_mass_divided_by_count_fraction': p.stats(rows[affected, 0]/share[affected]),
                'effective_cells_simpson': p.stats(rows[affected, 1]),
                'top1_attention_mass': p.stats(rows[affected, 2]),
                'key_cosine_vs_original192': p.stats(cosine[affected]),
                'key_cosine_p10_vs_original192': float(np.quantile(cosine[affected], .1)),
                'key_cosine_min_vs_original192': float(cosine[affected].min()),
                'key_cosine_below_095_count': int((cosine[affected] < .95).sum()),
                'head_standardized_RMSE_change_vs_original192': p.stats(pred_rmse[affected]),
            },
            'counterfactual_is_pure_cell_removal': variant != 'cap384',
        }
        report['variants'][variant] = result
        per_pert_path = folder/'added_cell_attention_per_pert.json'
        if per_pert_path.exists():
            # A reused artifact may be hard-linked to its immutable source run.
            assert c.panel.read_json(per_pert_path) == per_pert
        else:
            c.write(per_pert_path, per_pert)
        c.write(report_path, report)
        print('ADDED_CELL_ATTENTION', variant, result, flush=True)
        del model, inp, source, subset_bag, subset_mask
        gc.collect(); torch.cuda.empty_cache()


def arm(args):
    assert (args.out/'inputs'/(args.variant+'.npz')).exists()
    p.arm(args)
    if args.variant == 'all_cells':
        source = p.EXP/(os.environ['SOURCE_RUN']+'-1')
        # Normalizer follow-up confirmation sources can carry just new-arm results.
        refs = {r['seed']: r for r in c.panel.read_json(source/'results.json') if r['variant'] == 'all_cells'}
        for row in c.panel.read_json(args.out/'results.json'):
            if row['variant'] == 'all_cells' and row['seed'] in refs:
                ref = refs[row['seed']]
                assert row['tune_PD'] == ref['tune_PD']
                assert row['step03_hold_PD'] == ref['step03_hold_PD']
                assert row['input_artifact_hashes'] == ref['input_artifact_hashes']
        print('SAVED_ALL_CELL_SCORE_REPRODUCED', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'attention', 'arm', 'verify'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--variant', choices=('all_cells', VARIANT), default=VARIANT)
    parser.add_argument('--variants', default='cap384,all_cells')
    parser.add_argument('--seeds', default='123460')
    args = parser.parse_args()
    t.s.a.b.guard()
    t.ROOT = args.out/'active'
    c.base.seed_all(123460)
    d.PRESERVE_QUERY_CORE = True
    c.a.frozen.representations = p.h.representations
    if args.phase == 'verify':
        p.verify(args)
    else:
        globals()[args.phase](args)


if __name__ == '__main__':
    main()
