"""FIT-only teacher probes with pinned baseline parity and explicit HOLD development use."""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_aligned_retune as t
from rico.experiments.archive import direct_mil_aligned_finishing as finishing

c, d, h, f = t.c, t.d, t.h, t.f
SEEDS = (123460, 123461, 123462)
PIN = 'configs/frozen_direct_mil_aligned_retuned_candidate_2026-09-29.json'
EXP = Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_teacher_input_probes')
RAW = Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_crossfit/work_v1/raw')
VARIANTS = ('baseline', 'stratified', 'full210', 'huber', 'cap384', 'all_cells')


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return {'n': int(a.size), 'mean': float(a.mean()), 'p50': float(np.quantile(a, .5)),
            'p90': float(np.quantile(a, .9)), 'max': float(a.max())}


def link_copy(source, destination):
    """Immutable copies; linked files are never overwritten by this module."""
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def baseline_replay(out):
    pin = c.panel.read_json(PIN)
    ctx = f.data(out/'active', f.MODE)
    rows = []
    for row in pin['per_seed']:
        folder = out/'reference/arms'/row['arm']
        assert c.base.sha(folder/'model.pt') == row['checkpoint_sha256']
        assert c.base.sha(folder/'hold.npz') == row['hold_prediction_sha256']
        assert ctx['hashes'] == row['input_artifact_hashes']
        model = f.initialize(out/'active', row['seed'])
        model.load_state_dict(torch.load(folder/'model.pt', map_location='cuda', weights_only=True)['state_dict'])
        model.eval()
        pred, _ = t.s.predict(model, ctx, .2, 4.)
        for split in d.SPLITS:
            for key, value in c.load(folder/(split+'.npz')).items():
                np.testing.assert_array_equal(pred[split][key], value)
        rows.append({k: row[k] for k in ('seed', 'tune_PD', 'step03_hold_PD', 'checkpoint_sha256')})
    c.write(out/'baseline_replay.json', {'verified': True, 'maximum_absolute_error': 0., 'rows': rows})
    print('PINNED_BASELINE_EXACT', json.dumps(rows), flush=True)


def prepare(args):
    source_run = os.environ.get('SOURCE_RUN', '').strip()
    if source_run:
        assert source_run.isdigit()
        source = EXP/(source_run+'-1')
        cloud = c.panel.read_json(source/'cloud_results.ref.json')
        assert cloud['all_cloud_files_verified']
        from viper.gcs import GcsProvider
        from viper.references import GcsStageResultSnapshotRef
        snap = GcsStageResultSnapshotRef(**cloud['snapshot'])
        args.out.mkdir(parents=True, exist_ok=False)
        provider = GcsProvider(args.out, t.s.a.BUCKET)
        prefix = f'experiments/direct_mil_press_graph/{source_run}/'
        entries = [e for e in provider.list_files(snap) if e.path.startswith(prefix)]
        wanted = ('active/', 'reference/', 'cells/', 'inputs/', 'variants/')
        def one(entry):
            rel = entry.path.removeprefix(prefix)
            if not rel.startswith(wanted):
                return None
            old, new = source/rel, args.out/rel
            assert c.base.sha(old) == entry.sha256
            new.parent.mkdir(parents=True, exist_ok=True)
            link_copy(old, new)
            return {'path': rel, 'sha256': entry.sha256}
        with ThreadPoolExecutor(max_workers=6) as pool:
            receipts = [r for r in pool.map(one, entries) if r is not None]
        (args.out/'code').mkdir()
        c.write(args.out/'reuse_receipt.json', {'snapshot': cloud['snapshot'], 'files': receipts})
    else:
        pin = c.panel.read_json(PIN)
        assert c.panel.read_json(finishing.PARENT/'cloud_results.ref.json')['snapshot'] == pin['viper']['snapshot']
        finishing.prepare(args)
    baseline_replay(args.out)
    c.write(args.out/'protocol.json', {
        'source_commit': os.environ['GITHUB_SHA'], 'github_run_id': os.environ['GITHUB_RUN_ID'],
        'baseline_receipt': PIN, 'baseline_receipt_sha256': c.base.sha(Path(PIN)),
        'baseline_mean_HOLD': c.panel.read_json(PIN)['mean_HOLD'], 'source_run': source_run or None,
        'teacher_seed': 123460, 'student_seeds': SEEDS, 'teacher_epoch': 25, 'student_epoch': 16,
        'scorer': {'temperature': .2, 'family_weight': 4., 'all_donors': 1427},
        'student_LR': .001, 'metric_LR': .003, 'FIT_only_parameter_fitting': True,
        'FIT_plus_TUNE_refit': False, 'HOLD_guided_development_selection': True,
        'HOLD_is_independent_test': False, 'TUNE_guardrail': 'mean baseline minus0.0015',
        'sampling': 'Eight per-perturbation magnitude quantiles, proportional integer quotas, uniform without replacement inside strata; no extreme oversampling.',
        'magnitude': 'RMS of exact raw210 matched-control residual coefficients; no TUNE/HOLD response data.',
        'sampling_normalizer': 'Frozen valid sampled FIT baseline moments to isolate sampling.',
        'full210': 'Direct raw FIT expression -> pinned coefficient encoder and identical OT anchors; never lift64-D bags.',
        'full210_initialization': 'Map original64-D first-layer weights through saved projection and affine normalizers; preserve all other initialized tensors. Complement directions initially have zero functional weight and are trainable.',
        'huber': 'Only standardized head coefficient MSE becomes2*Huber(delta1); factor2 matches MSE local curvature. Gene MSE, retrieval MSE and0.2 retrieval correlation unchanged.',
        'caps': 'After original screen, compare384 and all cells using fixed baseline normalization; preserve perturbation batch and optimizer schedule.',
        'promotion': 'Confirm promising canonical arms across all3 fixed student seeds; shared teacher seed fixed, no independent teacher-seed claim; fresh-process exact replay required.'})


def choose(magnitude, cap, seed, stratified):
    n = len(magnitude)
    if n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    if not stratified:
        return np.sort(rng.choice(n, cap, replace=False))
    strata = np.array_split(np.argsort(magnitude, kind='stable'), 8)
    sizes = np.array([len(x) for x in strata])
    quota = cap*sizes/n
    counts = np.floor(quota).astype(int)
    remainder = cap-int(counts.sum())
    counts[np.argsort(-(quota-counts), kind='stable')[:remainder]] += 1
    assert counts.sum() == cap and np.all(counts <= sizes)
    return np.sort(np.concatenate([rng.choice(ix, k, replace=False) for ix, k in zip(strata, counts)]))


def make_bag(cells, baseline, kind, seed=123460):
    counts = baseline['counts']
    cap = int(counts.max()) if kind == 'all_cells' else 384 if kind == 'cap384' else 192
    width = 210 if kind == 'full210' else 64
    bags = np.zeros((len(counts), cap, width), np.float32)
    indices = np.full((len(counts), cap), -1, np.int64)
    lookup = {str(cid): i for i, cid in enumerate(cells['cell_ids'])}
    mean64 = baseline['new_mean'] + baseline['new_std']*baseline['normalizer_mean_in_previous_coordinates']
    std64 = baseline['new_std']*baseline['normalizer_std_in_previous_coordinates']
    for j, pert in enumerate(baseline['perts_fit']):
        ix = np.flatnonzero(cells['labels'] == pert)
        if kind in ('baseline', 'full210', 'huber'):
            selected = np.array([lookup[str(cid)] for cid in baseline['cell_ids'][j, baseline['masks'][j]]])
        elif kind in ('cap384', 'all_cells'):
            selected = ix[c.a._select_even_rows(np.arange(len(ix)), cap)]
        else:
            magnitude = np.sqrt(np.mean(cells['coefficients210'][ix].astype(np.float64)**2, axis=1))
            selected = ix[choose(magnitude, cap, seed+j, kind == 'stratified')]
        indices[j, :len(selected)] = selected
    mask = indices >= 0
    if kind in ('baseline', 'huber'):
        return {'new_bags': baseline['new_bags'], 'masks': baseline['masks'], 'indices': indices,
                'mean': mean64, 'std': std64}
    raw = cells['coefficients210'] if width == 210 else cells['residual64']
    valid = raw[indices[mask]].astype(np.float64)
    mean = valid.mean(0, keepdims=True) if width == 210 else mean64
    std = np.maximum(valid.std(0, keepdims=True), 1e-6) if width == 210 else std64
    bags[mask] = ((valid-mean)/std).astype(np.float32)
    return {'new_bags': bags, 'masks': mask, 'indices': indices, 'mean': mean, 'std': std}


def build(args):
    if (args.out/'cells/full_FIT_cells.npz').exists():
        print('REUSING_HASH_CHECKED_FULL_FIT_CELLS', flush=True)
        return
    rebuild = args.out/'cells'
    rebuild.mkdir()
    for rel in ('parent/fixed', 'parent/labels', 'identities/'+f.MODE):
        shutil.copytree(args.out/'active'/rel, rebuild/rel, copy_function=link_copy)
    f.restore_population(rebuild)
    f.build_cells(rebuild, capture_full=True)
    f.check_frame(rebuild)
    base = c.load(args.out/'active/aligned_teacher_inputs.npz')
    rebuilt = c.load(rebuild/'aligned_teacher_inputs.npz')
    for key in ('cell_ids', 'masks', 'counts', 'coefficient_encoder', 'response_basis'):
        np.testing.assert_array_equal(base[key], rebuilt[key])
    normalized = ((rebuilt['new_bags'].astype(np.float64)-base['normalizer_mean_in_previous_coordinates'])/base['normalizer_std_in_previous_coordinates']).astype(np.float32)
    normalized[~base['masks']] = 0.
    np.testing.assert_array_equal(normalized, base['new_bags'])
    cells = c.load(rebuild/'full_FIT_cells.npz')
    projection_error = float(abs(cells['coefficients210']@base['response_basis']-cells['residual64']).max())
    assert projection_error < .003, projection_error
    (args.out/'inputs').mkdir()
    for kind in ('baseline', 'stratified', 'full210', 'huber'):
        c.save(args.out/'inputs'/(kind+'.npz'), **make_bag(cells, base, kind))
    c.write(args.out/'cell_rebuild_verification.json', {
        'original64_bags_bit_exact': True, 'direct210_to_original64_max_error': projection_error,
        'all210_mean_target_max_error': float(cells['maximum_coefficient_mean_error']),
        'FIT_cells': len(cells['cell_ids']), 'restored_cells': int(cells['restored'].sum()),
        'counts': stats(base['counts']), 'parameters_fitted_on_TUNE_or_HOLD': False})


def initialize_teacher(inp, base, seed=123460):
    c.base.seed_all(seed)
    model = c.base.PrivilegedTeacher(64, 128)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed+11)
        old = model.identity_query[0]
        expanded = nn.Linear(176, old.out_features)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :64].copy_(old.weight)
            expanded.bias.copy_(old.bias)
        model.identity_query[0] = expanded
    if inp['new_bags'].shape[-1] == 210:
        old = model.response_encoder[0]
        mean64 = base['new_mean'] + base['new_std']*base['normalizer_mean_in_previous_coordinates']
        std64 = base['new_std']*base['normalizer_std_in_previous_coordinates']
        mapping = (inp['std'].T*base['response_basis']/std64).astype(np.float32)
        offset = ((inp['mean']@base['response_basis']-mean64)/std64).astype(np.float32)
        with torch.random.fork_rng(devices=[0]):
            expanded = nn.Linear(210, old.out_features)
        with torch.no_grad():
            expanded.weight.copy_(old.weight@torch.from_numpy(mapping.T))
            expanded.bias.copy_(old.bias+torch.from_numpy(offset[0])@old.weight.T)
        model.response_encoder[0] = expanded
    return model.cuda()


def forward_bank(model, identity, bag, mask, trim=False):
    chunks = []
    start = 0
    while start < len(identity):
        stop = min(start+256, len(identity))
        end = int(mask[start:stop].sum(1).max()) if trim else bag.shape[1]
        # The eval fast path can materialize B*heads*cells^2 attention arrays.
        # Cap that allocation for uncapped bags without changing the model.
        while trim and (stop-start)*4*end*end > 64_000_000:
            stop = start+max(1, (stop-start)//2)
            end = int(mask[start:stop].sum(1).max())
        key, _ = model(identity[start:stop], bag[start:stop, :end], mask[start:stop, :end])
        chunks.append(key)
        start = stop
    return torch.cat(chunks)


def teacher_diagnostics(model, identity, inp, cells, baseline_keys):
    keys, concentration, restored_mass = [], [], []
    captured = []
    hook = model.attn_w.register_forward_hook(lambda module, inputs, output: captured.append(output.detach().squeeze(-1)))
    try:
        model.eval()
        with torch.no_grad():
            for start in range(0, len(identity), 256):
                stop = min(start+256, len(identity))
                mask = torch.as_tensor(inp['masks'][start:stop], device='cuda')
                bag = torch.as_tensor(inp['new_bags'][start:stop], device='cuda')
                key, _ = model(identity[start:stop], bag, mask)
                keys.append(key.cpu().numpy())
                weights = torch.softmax(captured.pop().masked_fill(~mask, -1e9), 1)
                effective = (1./weights.square().sum(1)).cpu().numpy()
                entropy = -(weights*weights.clamp_min(1e-30).log()).sum(1).cpu().numpy()
                concentration.extend(zip(effective, np.exp(entropy), weights.max(1).values.cpu().numpy()))
                selected = inp['indices'][start:stop]
                restored = (cells['restored'][np.maximum(selected, 0)] & (selected >= 0))
                restored_mass.extend((weights*torch.as_tensor(restored, device='cuda')).sum(1).cpu().numpy())
    finally:
        hook.remove()
    keys = np.concatenate(keys)
    cosine = (keys*baseline_keys).sum(1)/(np.linalg.norm(keys, axis=1)*np.linalg.norm(baseline_keys, axis=1))
    varying = np.sum(inp['masks'], axis=1) == 192
    conc = np.asarray(concentration)
    return {'key_cosine_all': stats(cosine), 'key_cosine_full_bags': stats(cosine[varying]),
            'effective_cells_simpson': stats(conc[:, 0]), 'effective_cells_entropy': stats(conc[:, 1]),
            'top1_attention_mass': stats(conc[:, 2]), 'restored_attention_mass_per_pert': stats(restored_mass)}, keys


def diagnostics(args):
    base = c.load(args.out/'active/aligned_teacher_inputs.npz')
    cells = c.load(args.out/'cells/full_FIT_cells.npz')
    baseline = c.load(args.out/'inputs/baseline.npz')
    targets = c.load(args.out/'active/parent/fixed/response_targets.npz')['rebuilt_fit']
    scale = np.maximum(targets.std(0), 1e-6)
    identity = torch.as_tensor(c.load(args.out/'active/identities'/f.MODE/'identity.npz')['identity_fit'], device='cuda')
    model = initialize_teacher(baseline, base)
    model.load_state_dict(torch.load(args.out/'active/teachers'/f.MODE/'teacher.pt', map_location='cuda', weights_only=True)['state_dict'])
    pinned_keys = c.load(args.out/'active/teachers'/f.MODE/'keys.npz')['keys']
    magnitude = np.sqrt(np.mean(cells['coefficients210'].astype(np.float64)**2, axis=1))
    report = {'counts': stats(base['counts']), 'perts_above192': int((base['counts'] > 192).sum()),
              'magnitude_retained': stats(magnitude[~cells['restored']]),
              'magnitude_restored': stats(magnitude[cells['restored']]), 'bags': {}}
    omitted_energy, half_cosine = [], []
    basis = base['response_basis']
    for j, pert in enumerate(base['perts_fit']):
        values = cells['coefficients210'][cells['labels'] == pert].astype(np.float64)
        omitted = values-(values@basis)@basis.T
        omitted_energy.append(float(np.square(omitted).sum()/max(np.square(values).sum(), 1e-30)))
        order = np.random.default_rng(9123460+j).permutation(len(values))
        if len(values) >= 8:
            a, b = np.array_split(order, 2)
            x, y = omitted[a].mean(0), omitted[b].mean(0)
            half_cosine.append(float(x@y/max(np.linalg.norm(x)*np.linalg.norm(y), 1e-30)))
    report['discarded210_energy_fraction'] = stats(omitted_energy)
    report['discarded_directions_split_half_cosine'] = stats(half_cosine)
    for kind, seeds in (('baseline', (123460,)), ('uniform', (123460,123461,123462)), ('stratified', (123460,123461,123462))):
        for seed in seeds:
            inp = baseline if kind == 'baseline' else make_bag(cells, base, kind, seed)
            errors, restored_fraction_errors = [], []
            sampled_restored = 0
            for j, pert in enumerate(base['perts_fit']):
                ix = np.flatnonzero(cells['labels'] == pert)
                chosen = inp['indices'][j, inp['masks'][j]]
                error = (cells['coefficients210'][chosen].mean(0)-cells['coefficients210'][ix].mean(0))/scale
                if len(ix) > 192:
                    errors.append(float(np.sqrt(np.mean(error**2))))
                    restored_fraction_errors.append(float(cells['restored'][chosen].mean()-cells['restored'][ix].mean()))
                sampled_restored += int(cells['restored'][chosen].sum())
            attention, keys = teacher_diagnostics(model, identity, inp, cells, pinned_keys)
            if kind == 'baseline':
                np.testing.assert_array_equal(keys, pinned_keys)
            report['bags'][f'{kind}_{seed}'] = {
                'standardized_bag_mean_RMSE_capped_perts': stats(errors),
                'restored_fraction_error_capped_perts': stats(restored_fraction_errors),
                'sampled_restored_cells': sampled_restored, 'sampled_cells': int(inp['masks'].sum()), **attention}
            c.write(args.out/'FIT_diagnostics.json', report)
            print('FIT_BAG_DIAGNOSTIC', kind, seed, json.dumps(report['bags'][f'{kind}_{seed}']), flush=True)
    del model, identity
    gc.collect(); torch.cuda.empty_cache()


def gradient_snapshot(terms, model, groups=False):
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    parameters = [p for name, p in named]
    result = {}
    for name, loss in terms.items():
        gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        if groups:
            result[name] = {}
            for group, predicate in (
                ('all_parameters', lambda name: True),
                ('teacher_key_trunk', lambda name: not name.startswith('coeff_head.')),
                ('coefficient_head', lambda name: name.startswith('coeff_head.')),
            ):
                values = [g.square().sum() for (parameter_name, _), g in zip(named, gradients)
                          if g is not None and predicate(parameter_name)]
                result[name][group] = float(torch.sqrt(torch.stack(values).sum())) if values else 0.
        else:
            result[name] = float(torch.sqrt(sum(g.square().sum() for g in gradients if g is not None)))
    return result


def final_gradient_diagnostics(out):
    """Matched checkpoint diagnostics distinguish key-trunk and head-only gradients."""
    base = c.load(out/'active/aligned_teacher_inputs.npz')
    response = c.load(out/'active/parent/fixed/response_targets.npz')
    identity = torch.as_tensor(c.load(out/'active/identities'/f.MODE/'identity.npz')['identity_fit'], device='cuda')
    coeff = torch.as_tensor(response['rebuilt_fit'], device='cuda')
    mean = torch.as_tensor(response['rebuilt_fit'].mean(0, keepdims=True), device='cuda')
    std = torch.as_tensor(np.maximum(response['rebuilt_fit'].std(0, keepdims=True), 1e-6), device='cuda')
    decoder = torch.as_tensor(response['decoder_rebuilt'], device='cuda')
    matched = torch.as_tensor(response['matched_restored_fit'], device='cuda')
    indices = torch.randperm(len(identity), generator=torch.Generator(device='cuda').manual_seed(123751), device='cuda')[:32]
    report = {'scope': 'Same32 FIT perturbations, frozen epoch25 teacher and final key bank; no optimizer step.',
              'FIT_indices': indices.cpu().tolist(), 'variants': {}}
    for folder in sorted((out/'variants').iterdir()):
        if not (folder/'teacher.pt').exists():
            continue
        variant = folder.name
        inp = c.load(out/'inputs'/(variant+'.npz'))
        model = initialize_teacher(inp, base)
        model.load_state_dict(torch.load(folder/'teacher.pt', map_location='cuda', weights_only=True)['state_dict'])
        model.train()
        bag = torch.as_tensor(inp['new_bags'][indices.cpu().numpy()], device='cuda')
        mask = torch.as_tensor(inp['masks'][indices.cpu().numpy()], device='cuda')
        end = int(mask.sum(1).max())
        key, pred_z = model(identity[indices], bag[:, :end], mask[:, :end])
        bank = torch.as_tensor(c.load(folder/'keys.npz')['keys'], device='cuda')
        logits = key@bank.T/.10
        logits[torch.arange(len(indices), device='cuda'), indices] = -1e9
        retr = torch.softmax(logits, 1)@coeff
        target = (coeff[indices]-mean)/std
        terms = {
            'coefficient_reconstruction': 2.*F.huber_loss(pred_z, target, delta=1.) if variant == 'huber' else F.mse_loss(pred_z, target),
            'gene_MSE': F.mse_loss((pred_z*std+mean)@decoder.T, matched[indices]),
            'retrieval_MSE': F.mse_loss((retr-mean)/std, target),
            'weighted_retrieval_corr': .20*(1.-c.base.rowcorr_t(retr, coeff[indices]).mean()),
        }
        report['variants'][variant] = {'loss_terms': {k: float(v.detach()) for k, v in terms.items()},
                                      'gradient_L2': gradient_snapshot(terms, model, groups=True),
                                      'checkpoint_sha256': c.base.sha(folder/'teacher.pt')}
        del model, bag, mask, key, pred_z, logits, retr, terms
        gc.collect(); torch.cuda.empty_cache()
    c.write(out/'loss_gradient_diagnostics.json', report)


def train_teacher(out, variant, inp):
    torch.cuda.reset_peak_memory_stats()
    base = c.load(out/'active/aligned_teacher_inputs.npz')
    response = c.load(out/'active/parent/fixed/response_targets.npz')
    identity_np = c.load(out/'active/identities'/f.MODE/'identity.npz')['identity_fit']
    model = initialize_teacher(inp, base)
    if variant == 'full210':
        old = initialize_teacher(c.load(out/'inputs/baseline.npz'), base)
        with torch.no_grad():
            # Same cells, corresponding raw encodings, independently normalized.
            x = torch.as_tensor(inp['new_bags'], device='cuda')
            y = torch.as_tensor(base['new_bags'], device='cuda')
            mask_check = torch.as_tensor(base['masks'], device='cuda')
            error = float(abs(model.response_encoder[0](x)[mask_check]-old.response_encoder[0](y)[mask_check]).max())
        assert error < .01, error
        c.write(out/'variants'/variant/'initialization.json', {'maximum_first_layer_error': error, 'projection_mapped_initialization': True})
        del old, x, y, mask_check
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.base.LR, weight_decay=c.base.WD, fused=True)
    identity = torch.as_tensor(identity_np, device='cuda')
    bag, mask = (torch.as_tensor(inp[k], device='cuda') for k in ('new_bags', 'masks'))
    coeff = torch.as_tensor(response['rebuilt_fit'], device='cuda')
    mean = torch.as_tensor(response['rebuilt_fit'].mean(0, keepdims=True), device='cuda')
    std = torch.as_tensor(np.maximum(response['rebuilt_fit'].std(0, keepdims=True), 1e-6), device='cuda')
    target = (coeff-mean)/std
    decoder = torch.as_tensor(response['decoder_rebuilt'], device='cuda')
    matched = torch.as_tensor(response['matched_restored_fit'], device='cuda')
    generator = torch.Generator(device='cuda').manual_seed(c.base.SEED+91)
    history, gradients = [], []
    trim = bag.shape[1] > 192
    for epoch in range(1, 26):
        model.eval()
        with torch.no_grad():
            lagged = forward_bank(model, identity, bag, mask, trim).detach()
        model.train()
        order = torch.randperm(len(identity), generator=generator, device='cuda')
        running = {}
        batches = 0
        for start in range(0, len(identity), c.base.BATCH):
            idx = order[start:start+c.base.BATCH]
            end = int(mask[idx].sum(1).max()) if trim else bag.shape[1]
            key, pred_z = model(identity[idx], bag[idx, :end], mask[idx, :end])
            pred = pred_z*std+mean
            logits = key@lagged.T/.10
            logits[torch.arange(len(idx), device='cuda'), idx] = -1e9
            retr = torch.softmax(logits, 1)@coeff
            mse = F.mse_loss(pred_z, target[idx])
            coefficient = 2.*F.huber_loss(pred_z, target[idx], delta=1.) if variant == 'huber' else mse
            terms = {'coefficient_reconstruction': coefficient,
                     'gene_MSE': F.mse_loss(pred@decoder.T, matched[idx]),
                     'retrieval_MSE': F.mse_loss((retr-mean)/std, target[idx]),
                     'weighted_retrieval_corr': .20*(1.-c.base.rowcorr_t(retr, coeff[idx]).mean())}
            loss = terms['coefficient_reconstruction']+terms['gene_MSE']+terms['retrieval_MSE']+terms['weighted_retrieval_corr']
            assert torch.isfinite(loss)
            if start == 0 and epoch in (1, 25):
                gradients.append({'epoch': epoch, 'gradient_L2': gradient_snapshot(terms, model),
                                  'head_standardized_MSE': float(mse.detach()),
                                  'head_errors_above_delta1_fraction': float(((pred_z-target[idx]).abs() > 1.).float().mean())})
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.base.GRAD_CLIP)
            optimizer.step()
            for name, value in {**terms, 'head_standardized_MSE': mse, 'total': loss}.items():
                running[name] = running.get(name, 0.)+float(value.detach())
            batches += 1
        row = {'epoch': epoch, **{k: v/batches for k, v in running.items()}}
        history.append(row)
        if epoch in (1, 5, 10, 15, 20, 25):
            print('TEACHER_PROBE', variant, json.dumps(row), flush=True)
        c.write(out/'variants'/variant/'training.json', {'history': history, 'gradients': gradients})
    model.eval()
    with torch.no_grad():
        keys = forward_bank(model, identity, bag, mask, trim).cpu().numpy()
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if variant == 'baseline':
        reference = torch.load(out/'active/teachers'/f.MODE/'teacher.pt', map_location='cpu', weights_only=True)['state_dict']
        for name in state:
            assert torch.equal(state[name], reference[name]), name
        np.testing.assert_array_equal(keys, c.load(out/'active/teachers'/f.MODE/'keys.npz')['keys'])
        print('TEACHER_TRAINER_BASELINE_BIT_EXACT', flush=True)
    folder = out/'variants'/variant
    torch.save({'state_dict': state, 'epoch': 25, 'cell_width': bag.shape[-1], 'variant': variant}, folder/'teacher.pt')
    c.save(folder/'keys.npz', keys=keys)
    c.write(folder/'metadata.json', {'variant': variant, 'input_sha256': c.base.sha(out/'inputs'/(variant+'.npz')),
                                   'checkpoint_sha256': c.base.sha(folder/'teacher.pt'), 'keys_sha256': c.base.sha(folder/'keys.npz'),
                                   'teacher_seed': c.base.SEED, 'epoch': 25, 'head_loss': '2*Huber_delta1' if variant == 'huber' else 'MSE',
                                   'maximum_bag_width': bag.shape[1], 'sampled_cells': int(mask.sum()),
                                   'peak_CUDA_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                                   'unchanged_gene_and_retrieval_losses': True})
    del model, optimizer, bag, mask, lagged
    gc.collect(); torch.cuda.empty_cache()


def context(out, variant):
    ctx = f.data(out/'active', f.MODE)
    folder = out/'variants'/variant
    ctx['keys'] = F.normalize(torch.as_tensor(c.load(folder/'keys.npz')['keys'], device='cuda'), dim=1)
    ctx['hashes'].update(active_teacher=c.base.sha(folder/'teacher.pt'), active_keys=c.base.sha(folder/'keys.npz'),
                         teacher_inputs=c.base.sha(out/'inputs'/(variant+'.npz')))
    return ctx


def arm(args):
    variant = args.variant
    folder = args.out/'variants'/variant
    folder.mkdir(parents=True, exist_ok=True)
    input_path = args.out/'inputs'/(variant+'.npz')
    if not input_path.exists():
        c.save(input_path, **make_bag(c.load(args.out/'cells/full_FIT_cells.npz'), c.load(args.out/'active/aligned_teacher_inputs.npz'), variant))
    inp = c.load(input_path)
    if not (folder/'teacher.pt').exists():
        train_teacher(args.out, variant, inp)
    t.SEEDS = tuple(int(s) for s in args.seeds.split(','))
    assert set(t.SEEDS) <= set(SEEDS)
    t.context = lambda out, teacher=25: context(out, variant)
    rows = t.train_curve(args.out, 25, .2, 4., (16,), variant, metric_lr_multiplier=3.)
    for row in rows:
        row.update(variant=variant, changed_components=[] if variant == 'baseline' else [variant],
                   teacher_input_width=inp['new_bags'].shape[-1], teacher_cell_cap=inp['new_bags'].shape[1])
    if variant == 'baseline':
        refs = {r['seed']: r for r in c.panel.read_json(PIN)['per_seed']}
        for row in rows:
            ref = torch.load(args.out/'reference/arms'/refs[row['seed']]['arm']/'model.pt', map_location='cpu', weights_only=True)['state_dict']
            new = torch.load(args.out/'arms'/row['arm']/'model.pt', map_location='cpu', weights_only=True)['state_dict']
            for name in ref:
                assert torch.equal(ref[name], new[name]), name
    previous = c.panel.read_json(args.out/'results.json') if (args.out/'results.json').exists() else []
    t.evaluate_rows(args.out, previous+rows)
    summarize(args.out)


def summarize(out):
    rows = c.panel.read_json(out/'results.json')
    refs = {r['seed']: r for r in c.panel.read_json(PIN)['per_seed']}
    summary = []
    for variant in dict.fromkeys(r['variant'] for r in rows):
        rr = [r for r in rows if r['variant'] == variant]
        assert len({r['seed'] for r in rr}) == len(rr)
        summary.append({'variant': variant, 'seeds': [r['seed'] for r in rr],
                        'mean_HOLD': float(np.mean([r['step03_hold_PD'] for r in rr])),
                        'mean_TUNE': float(np.mean([r['tune_PD'] for r in rr])),
                        'paired_delta_HOLD': float(np.mean([r['step03_hold_PD']-refs[r['seed']]['step03_hold_PD'] for r in rr])),
                        'paired_delta_TUNE': float(np.mean([r['tune_PD']-refs[r['seed']]['tune_PD'] for r in rr])),
                        'three_seed_confirmed': {r['seed'] for r in rr} == set(SEEDS)})
    c.write(out/'summary.json', {'configurations': summary, 'all_completed_HOLD_reported': True,
                               'HOLD_is_independent_test': False, 'selection_uses_HOLD': True})


def verify(args):
    baseline_replay(args.out)
    base = c.load(args.out/'active/aligned_teacher_inputs.npz')
    identity = torch.as_tensor(c.load(args.out/'active/identities'/f.MODE/'identity.npz')['identity_fit'], device='cuda')
    rows = c.panel.read_json(args.out/'results.json')
    for variant in dict.fromkeys(r['variant'] for r in rows):
        inp = c.load(args.out/'inputs'/(variant+'.npz'))
        folder = args.out/'variants'/variant
        model = initialize_teacher(inp, base)
        model.load_state_dict(torch.load(folder/'teacher.pt', map_location='cuda', weights_only=True)['state_dict'])
        model.eval()
        with torch.no_grad():
            keys = forward_bank(model, identity, torch.as_tensor(inp['new_bags'], device='cuda'),
                                torch.as_tensor(inp['masks'], device='cuda'), inp['new_bags'].shape[1] > 192).cpu().numpy()
        np.testing.assert_array_equal(keys, c.load(folder/'keys.npz')['keys'])
    for row in rows:
        ctx = context(args.out, row['variant'])
        assert ctx['hashes'] == row['input_artifact_hashes']
        folder = args.out/'arms'/row['arm']
        assert c.base.sha(folder/'model.pt') == row['checkpoint_sha256']
        model = f.initialize(args.out/'active', row['seed'])
        model.load_state_dict(torch.load(folder/'model.pt', map_location='cuda', weights_only=True)['state_dict'])
        model.eval()
        pred, _ = t.s.predict(model, ctx, .2, 4.)
        for split in d.SPLITS:
            for key, value in c.load(folder/(split+'.npz')).items():
                np.testing.assert_array_equal(pred[split][key], value)
    final_gradient_diagnostics(args.out)
    c.write(args.out/'runner_verification.json', {'verified': True, 'maximum_absolute_error': 0.,
                                               'arms_replayed': len(rows), 'all_teacher_keys_exact': True,
                                               'pinned_baseline_all_seeds_exact': True, 'FIT_only_fitting': True,
                                               'HOLD_is_independent_test': False})
    print('TEACHER_PROBE_REPLAY_EXACT', len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'build', 'diagnostics', 'arm', 'verify'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--seeds', default='123460')
    args = parser.parse_args()
    t.s.a.b.guard()
    t.ROOT = args.out/'active'
    c.base.seed_all(123460)
    d.PRESERVE_QUERY_CORE = True
    c.a.frozen.representations = h.representations
    globals()[args.phase](args)


if __name__ == '__main__':
    main()
