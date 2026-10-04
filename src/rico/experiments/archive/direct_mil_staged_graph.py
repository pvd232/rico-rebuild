"""Stage 1: original spectral-G/GenePT on the fully aligned, frozen teacher.

FIT-only response seeds and training. All additions retain the parent's identity,
scorer, optimizer rates, objective, 16 epochs and output reconstruction. HOLD is
an explicitly reported development endpoint. This module never promotes pins.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.domain.archive.staged_graph_direct_mil import StagedGraphStudent
from rico.experiments.archive import direct_mil_teacher_input_probes as parent

t, c, d, h, f = parent.t, parent.c, parent.d, parent.h, parent.f
PIN = Path(parent.PIN)
GRAPH_PIN = Path('configs/direct_mil_staged_graph_sources_2026-09-29.json')
ROOT = Path('/home/machina/rico-controlstate-stopping-experiment')
SOURCE_RUN = '36527806787'
CACHE = ROOT / 'direct_mil_aligned_cell_norm' / (SOURCE_RUN + '-1')
B_CACHE = ROOT / 'direct_mil_integration_inputs_20260929/b'
SPLITS = ('fit', 'tune', 'hold')
VARIANTS = ('baseline', 'graph', 'graph_genept')


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu(item) for key, item in value.items()}
    return value


def representations(model, ctx, split, idx=None):
    if not isinstance(model, StagedGraphStudent):
        return h.representations(model, ctx, split, idx)
    common = ctx['student_features'][split]
    graph = ctx['graph'][split]
    if idx is not None:
        common = common[idx]
        graph = {key: value[idx] for key, value in graph.items()}
    return model(common, graph), model.metric(common), model.metric(ctx['student_features']['fit'])


def context(out):
    ctx = f.data(out / 'active', f.MODE)
    path = out / 'graph/graph_tensors.pt'
    if path.exists():
        ctx['graph'] = torch.load(path, map_location='cuda', weights_only=True)
    return ctx


def initialize(out, seed, variant):
    c.base.seed_all(seed)
    original = f.initialize(out / 'active', seed)
    return original if variant == 'baseline' else StagedGraphStudent(original, variant == 'graph_genept')


def optimizer(model):
    student = list(model.student.parameters())
    if isinstance(model, StagedGraphStudent):
        student += model.graph_parameters()
    return torch.optim.AdamW([
        {'params': student, 'lr': .001},
        {'params': model.metric.parameters(), 'lr': .003},
    ], lr=.001, weight_decay=.0001, fused=True)


def restore(args):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'code').mkdir()
    pin = c.panel.read_json(PIN)
    snap = GcsStageResultSnapshotRef(**pin['viper']['snapshot'])
    provider = GcsProvider(args.out, snap.bucket)
    prefix = f'experiments/direct_mil_press_graph/{SOURCE_RUN}/'
    selected = {row['arm'] for row in pin['per_seed']}
    entries = []
    for entry in provider.list_files(snap):
        if not entry.path.startswith(prefix):
            continue
        rel = entry.path.removeprefix(prefix)
        if rel.startswith('active/') or rel == 'normalization_contract.json' or any(
                rel.startswith('arms/' + arm + '/') for arm in selected):
            entries.append(entry)
    assert entries and any(e.path.endswith('aligned_teacher_inputs.npz') for e in entries)

    def copy_one(entry):
        rel = entry.path.removeprefix(prefix)
        dest = args.out / ('reference/' + rel if rel.startswith('arms/') else rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        cached = CACHE / rel
        if cached.exists() and c.base.sha(cached) == entry.sha256:
            parent.link_copy(cached, dest)
        else:
            provider.fetch_to_path(provider.file_ref(snap, entry.path), entry, dest)
        assert c.base.sha(dest) == entry.sha256
        return {'path': str(dest.relative_to(args.out)), 'sha256': entry.sha256, 'viper_path': entry.path}

    with ThreadPoolExecutor(max_workers=6) as pool:
        receipts = list(pool.map(copy_one, entries))
    c.write(args.out / 'source_receipts.json', {'snapshot': pin['viper']['snapshot'], 'files': receipts})
    parent.baseline_replay(args.out)
    manifests, b_receipts = {}, {}
    for name, artifact in c.panel.read_json(GRAPH_PIN)['files'].items():
        source = GcsStageResultSnapshotRef(**{key: artifact[key] for key in
            ('kind', 'bucket', 'prefix', 'owner', 'workspace', 'revision')})
        if source.revision not in manifests:
            manifests[source.revision] = {e.path: e for e in provider.list_files(source)}
        entry = manifests[source.revision][artifact['path']]
        assert entry.sha256 == artifact['sha256']
        dest = args.out / 'sources_b' / Path(artifact['path']).name
        dest.parent.mkdir(exist_ok=True)
        cache = B_CACHE / dest.name
        if cache.exists() and c.base.sha(cache) == entry.sha256:
            parent.link_copy(cache, dest)
        else:
            provider.fetch_to_path(provider.file_ref(source, entry.path), entry, dest)
        assert c.base.sha(dest) == entry.sha256
        b_receipts[name] = {**artifact, 'local_path': str(dest.relative_to(args.out))}
    c.write(args.out / 'graph_source_receipts.json', b_receipts)
    shutil.copyfile(PIN, args.out / PIN.name)
    shutil.copyfile(GRAPH_PIN, args.out / GRAPH_PIN.name)
    c.write(args.out / 'protocol.json', {
        'stage': 1, 'source_commit': os.environ['GITHUB_SHA'], 'github_run_id': os.environ['GITHUB_RUN_ID'],
        'base_receipt': str(PIN), 'base_receipt_sha256': c.base.sha(PIN),
        'base_canonical_HOLD': pin['canonical_HOLD'], 'base_mean_HOLD': pin['mean_HOLD'],
        'screen': list(VARIANTS), 'canonical_seed': 123460, 'confirmation_seeds': [123461, 123462],
        'confirmation_rule': 'If either new canonical arm has positive HOLD change and TUNE >= paired baseline minus0.0015, confirm BOTH new arms on the two remaining fixed student seeds.',
        'promotion_rule': 'Candidate only if paired three-student mean HOLD improves and mean TUNE >= baseline minus0.0015; no automatic serving-pointer changes.',
        'teacher': 'Same fully aligned epoch25 teacher keys, no retraining.',
        'identity': 'Same Family64+intact interaction112 for student, teacher and learned biological similarity.',
        'student_epochs': 16, 'student_LR': .001, 'biological_similarity_LR': .003,
        'graph_LR': .001, 'weight_decay': .0001, 'gradient_clip': 5., 'batch_size': 128,
        'scorer_temperature': .2, 'biological_weight': 4., 'donors': 1427,
        'loss': 'raw coefficient MSE +0.2 coefficient correlation +1 cosine alignment +existing0.1/64 biological-head anchor',
        'graph': 'Original fixed spectral top4, two hops; clamp observed FIT nodes; learned64x64 message, alpha init0.38; exact top16 Family64 KNN atT0.18 after query exclusion.',
        'graph_coordinates': 'FIT-only uncentered SVD64 of aligned rebuilt_fit, standardized with FIT perturbation moments; distinct from teacher cell normalization.',
        'genept': 'Pinned FIT-preprocessed GenePT64, zero-initialized learned64x64 map on unknown nodes only.',
        'initialization': 'Preserve original176 affine operation; add zero64->256 affine graph contribution before SiLU; exact zero-addition prediction parity.',
        'fixed': 'Populations, FIT transformations, identity176, teacher keys, donor values, decoder, control prediction, shift ridge10000, output gain1, optimizer schedule and objective.',
        'FIT_only_parameter_fitting': True, 'FIT_plus_TUNE_refit': False,
        'HOLD_guided_development_selection': True, 'HOLD_is_independent_test': False,
        'withholding': False, 'varpro': False, 'unified_scorer': False,
    })


def build_graph(args):
    ctx = context(args.out)
    source = args.out / 'sources_b'
    with np.load(source / 'evaluation_arrays.npz', allow_pickle=False) as axes:
        for split in SPLITS:
            np.testing.assert_array_equal(axes['perts_' + split], ctx['perts'][split])
    template = torch.load(source / 'graph_tensors.pt', map_location='cuda', weights_only=True)
    with np.load(source / 'graph_topology_and_donors.npz', allow_pickle=False) as z:
        nodes = {split: torch.as_tensor(z['nodes_' + split], device='cuda') for split in SPLITS}
    roots = torch.cat([nodes[split][:, 0] for split in SPLITS])
    assert torch.equal(roots.sort().values, torch.arange(len(roots), device='cuda'))
    nf = len(ctx['perts']['fit'])
    assert nf == 1427 and len(roots) == 2057
    family = torch.empty(len(roots), 64, device='cuda')
    for split in SPLITS:
        assert nodes[split].shape == (len(ctx['perts'][split]), 21)
        family[nodes[split][:, 0]] = ctx['student_features'][split][:, :64]
    fit = family[nodes['fit'][:, 0]]
    normalized = F.normalize((family - fit.mean(0)) / fit.std(0, unbiased=False).clamp_min(1e-6), dim=1)
    similarity = normalized @ normalized[nodes['fit'][:, 0]].T
    candidate_logits, candidate_donors = similarity.topk(17, dim=1)
    memory = ctx['memory'].cpu().numpy()
    _, _, vh = np.linalg.svd(memory.astype(np.float64), full_matrices=False)
    basis = vh[:64].T.astype(np.float32)
    coordinates = memory @ basis
    mean = coordinates.mean(0, keepdims=True)
    std = np.maximum(coordinates.std(0, keepdims=True), 1e-6)
    values = torch.as_tensor((coordinates - mean) / std, device='cuda')
    row_for_node = torch.full((len(roots),), -1, dtype=torch.long, device='cuda')
    row_for_node[nodes['fit'][:, 0]] = torch.arange(nf, device='cuda')
    graphs, receipts, audit = {}, {}, {}
    for split in SPLITS:
        local = nodes[split]
        donors, logits = candidate_donors[local], candidate_logits[local].clone()
        if split == 'fit':
            excluded = torch.arange(nf, device='cuda')[:, None, None]
            logits.masked_fill_(donors == excluded, -torch.inf)
        top = logits.topk(16, dim=-1)
        selected = torch.gather(donors, 2, top.indices)
        weights = F.softmax(top.values / .18, dim=-1)
        proxy = (weights[..., None] * values[selected]).sum(2)
        observed_row = row_for_node[local]
        observed = observed_row >= 0
        if split == 'fit':
            observed &= observed_row != torch.arange(nf, device='cuda')[:, None]
            assert not (selected == excluded).any()
        assert not observed[:, 0].any()
        seeds = torch.where(observed[..., None], values[observed_row.clamp_min(0)], proxy)
        graphs[split] = {'seed': seeds, 'observed': observed,
                        **{key: template[split][key] for key in ('text', 'root_weight', 'child_weight')}}
        assert graphs[split]['text'].shape == seeds.shape
        assert all(torch.isfinite(value).all() for value in graphs[split].values())
        for key in ('root_weight', 'child_weight'):
            weight = graphs[split][key]
            assert (weight >= 0).all()
            total = weight.sum(-1)
            assert ((total == 0) | torch.isclose(total, torch.ones_like(total))).all()
        # Verify returned donors are the actual top16 among all eligible FIT rows.
        probe = torch.arange(min(64, len(local)), device='cuda')
        exact = similarity[local[probe]].clone()
        if split == 'fit':
            exact.scatter_(2, probe[:, None, None].expand(-1, 21, 1), -torch.inf)
        torch.testing.assert_close(top.values[probe], exact.topk(16, dim=-1).values, rtol=0, atol=0)
        # Altering a query's response64 value cannot affect any of its graph seeds.
        if split == 'fit':
            altered = values.clone(); altered[0] += 1000.
            altered_proxy = (weights[:1, ..., None] * altered[selected[:1]]).sum(2)
            altered_seed = torch.where(observed[:1, ..., None], altered[observed_row[:1].clamp_min(0)], altered_proxy)
            assert torch.equal(altered_seed, seeds[:1])
        receipts.update({'nodes_' + split: local.cpu().numpy(), 'knn_donors_' + split: selected.cpu().numpy(),
                         'observed_' + split: observed.cpu().numpy()})
        audit[split] = {'queries': len(local), 'observed_node_fraction': float(observed.float().mean()),
                        'root_unobserved': True, 'eligible_top16_verified': True}
    folder = args.out / 'graph'; folder.mkdir()
    torch.save(cpu(graphs), folder / 'graph_tensors.pt')
    c.save(folder / 'response_projection.npz', basis=basis, mean=mean, std=std)
    c.save(folder / 'topology_and_donors.npz', **receipts)
    c.write(folder / 'manifest.json', {'sha256': {p.name: c.base.sha(p) for p in folder.iterdir()},
        'splits': audit, 'source_identity_sha256': ctx['hashes']['active_identity'],
        'source_responses_sha256': ctx['hashes']['response_targets.npz'],
        'query_response_value_mutation_has_no_effect': True,
        'direct_query_response_excluded_all_21_positions_and_KNN': True,
        'global_transforms_FIT_fitted_not_query_crossfitted': True})
    print('GRAPH_BUILT', json.dumps(audit), flush=True)


def preflight(args):
    ctx = context(args.out)
    ref = c.panel.read_json(PIN)['per_seed'][0]
    baseline = initialize(args.out, 123460, 'baseline')
    baseline.load_state_dict(torch.load(args.out / 'reference/arms' / ref['arm'] / 'model.pt',
                                       map_location='cuda', weights_only=True)['state_dict'])
    baseline.eval()
    old, _ = t.s.predict(baseline, ctx, .2, 4.)
    expanded = StagedGraphStudent(baseline, True).eval()
    new, _ = t.s.predict(expanded, ctx, .2, 4.)
    for split in SPLITS:
        for key in old[split]:
            np.testing.assert_array_equal(old[split][key], new[split][key])
    models = [initialize(args.out, 123460, variant) for variant in VARIANTS]
    for model in models[1:]:
        for key, value in models[0].state_dict().items():
            assert torch.equal(value, model.state_dict()[key]), key
    fresh, _ = t.s.predict(models[0], ctx, .2, 4.)
    for model in models[1:]:
        pred, _ = t.s.predict(model, ctx, .2, 4.)
        for split in SPLITS:
            for key in fresh[split]:
                np.testing.assert_array_equal(fresh[split][key], pred[split][key])
    model = models[2]; opt = optimizer(model); idx = torch.arange(32, device='cuda')
    gradient_checks = []
    for step in range(3):
        loss = c.a.learning.terms(model, ctx, 'fit', {}, idx)[0] + model.anchor_loss()
        opt.zero_grad(set_to_none=True); loss.backward()
        norms = {name: float(param.grad.norm()) if param.grad is not None else 0.
                 for name, param in model.named_parameters() if name in
                 ('graph_input.weight', 'msg.weight', 'alpha_logit', 'text_projection.weight', 'metric.weight')}
        gradient_checks.append(norms)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True); opt.step()
    assert all(value > 0 for value in gradient_checks[-1].values()), gradient_checks
    # Text on observed positions must have zero effect, even after learning starts.
    graph = {key: value[:32].clone() for key, value in ctx['graph']['fit'].items()}
    prior = model.graph_state(graph).detach()
    graph['text'][graph['observed']] += 1000.
    assert torch.equal(prior, model.graph_state(graph).detach())
    from rico.experiments.archive.direct_mil_graph_probe import GraphStudent as OriginalGraph
    original_graph = OriginalGraph(torch.device('cuda'))
    original_graph.student = torch.nn.Identity()
    original_graph.msg.load_state_dict(model.msg.state_dict())
    original_graph.text_projection.load_state_dict(model.text_projection.state_dict())
    with torch.no_grad():
        original_graph.alpha_logit.copy_(model.alpha_logit)
        original_state = original_graph(ctx['student_features']['fit'][:32], graph, idx, use_text=True)[:, -64:]
        assert torch.equal(original_state, model.graph_state(graph))
    c.write(args.out / 'preflight.json', {'verified': True, 'frozen_checkpoint_zero_addition_replay_max_error': 0.,
        'all_three_fresh_initializations_predictions_exact': True, 'preserved_core_and_metric_tensors_exact': True,
        'observed_node_text_has_no_effect': True, 'original_graph_operator_exact': True,
        'gradient_norms_first_three_steps': gradient_checks})
    print('STAGED_PREFLIGHT_EXACT', flush=True)


def row_losses(model, ctx, split):
    with torch.no_grad():
        return c.pop.numeric_terms(c.a.learning.terms(model, ctx, split, {}))


def arm(args):
    seed, variant = args.seed, args.variant
    assert variant in VARIANTS and seed in parent.SEEDS
    ctx = context(args.out); model = initialize(args.out, seed, variant); opt = optimizer(model)
    generator = torch.Generator(device='cuda').manual_seed(seed + 29)
    history = []
    for epoch in range(1, 17):
        model.train(); order = torch.randperm(d.NF, generator=generator, device='cuda')
        for start in range(0, d.NF, 128):
            loss = c.a.learning.terms(model, ctx, 'fit', {}, order[start:start+128])[0] + model.anchor_loss()
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True); opt.step()
        model.eval()
        history.append({'epoch': epoch, 'similarity_anchor_loss': float(model.anchor_loss().detach()),
                        **{split: row_losses(model, ctx, split) for split in ('fit', 'tune')}})
        if epoch in (1, 8, 16):
            print('STAGED_EPOCH', variant, seed, epoch, json.dumps(history[-1]), flush=True)
    ref = next(row for row in c.panel.read_json(PIN)['per_seed'] if row['seed'] == seed)
    pred, diagnostics = t.s.predict(model, ctx, .2, 4.)
    if variant == 'baseline':
        saved = torch.load(args.out / 'reference/arms' / ref['arm'] / 'model.pt', map_location='cuda', weights_only=True)['state_dict']
        for key, value in saved.items():
            assert torch.equal(model.state_dict()[key], value), key
        for split in SPLITS:
            for key, value in c.load(args.out / 'reference/arms' / ref['arm'] / (split + '.npz')).items():
                np.testing.assert_array_equal(pred[split][key], value)
    name = f'{variant}_s{seed}_e16'; folder = args.out / 'arms' / name; folder.mkdir(parents=True)
    torch.save({'state_dict': cpu(model.state_dict()), 'seed': seed, 'variant': variant, 'epoch': 16}, folder / 'model.pt')
    for split in SPLITS:
        c.save(folder / (split + '.npz'), **pred[split])
    tune = c.load(args.out / 'active/parent/labels/tune.npz')
    np.testing.assert_array_equal(tune['perts'], ctx['perts']['tune'])
    row = {'arm': name, 'variant': variant, 'seed': seed, 'student_epoch': 16,
           'teacher_retrained': False, 'history': history, 'retrieval': diagnostics,
           'TUNE_PD': float(c.panel.pearson_delta(pred['tune']['gene_delta'], tune['gene_delta'])),
           'teacher_alignment_FIT': float(F.cosine_similarity(torch.as_tensor(pred['fit']['student_query'], device='cuda'), ctx['keys']).mean()),
           'input_artifact_hashes': ctx['hashes'], 'graph_sha256': c.base.sha(args.out / 'graph/graph_tensors.pt'),
           'checkpoint_sha256': c.base.sha(folder / 'model.pt'), 'HOLD_prediction_sha256': c.base.sha(folder / 'hold.npz'),
           'source_commit': os.environ['GITHUB_SHA'], 'github_run_id': os.environ['GITHUB_RUN_ID'],
           'baseline_fresh_training_exact': variant == 'baseline'}
    if isinstance(model, StagedGraphStudent):
        row['graph_parameters'] = {'input_norm': float(model.graph_input.weight.norm().detach()),
            'message_delta_norm': float((model.msg.weight - torch.eye(64, device='cuda')).norm().detach()),
            'alpha': float(model.alpha_logit.sigmoid().detach()),
            'text_projection_norm': float(model.text_projection.weight.norm().detach())}
    c.write(folder / 'prediction_freeze.json', row)
    hold = c.load(args.out / 'active/parent/labels/hold.npz')
    np.testing.assert_array_equal(hold['perts'], ctx['perts']['hold'])
    row['HOLD_PD'] = float(c.panel.pearson_delta(pred['hold']['gene_delta'], hold['gene_delta']))
    row['delta_HOLD'] = row['HOLD_PD'] - ref['step03_hold_PD']
    row['delta_TUNE'] = row['TUNE_PD'] - ref['tune_PD']
    c.write(folder / 'result.json', row)
    summarize(args.out)
    print('STAGED_RESULT', json.dumps({key: row[key] for key in ('arm', 'TUNE_PD', 'HOLD_PD', 'delta_HOLD', 'delta_TUNE')}), flush=True)
    del model, opt, ctx; gc.collect(); torch.cuda.empty_cache()


def summarize(out):
    rows = [c.panel.read_json(path) for path in sorted((out / 'arms').glob('*/result.json'))]
    confirm = any(row['variant'] != 'baseline' and row['seed'] == 123460 and row['delta_HOLD'] > 0
                  and row['delta_TUNE'] >= -.0015 for row in rows)
    groups = []
    for variant in ('graph', 'graph_genept'):
        values = [row for row in rows if row['variant'] == variant]
        if not values:
            continue
        complete = {row['seed'] for row in values} == set(parent.SEEDS)
        delta = float(np.mean([row['delta_HOLD'] for row in values]))
        tune_delta = float(np.mean([row['delta_TUNE'] for row in values]))
        groups.append({'variant': variant, 'seeds': [row['seed'] for row in values],
                       'mean_HOLD': float(np.mean([row['HOLD_PD'] for row in values])),
                       'mean_TUNE': float(np.mean([row['TUNE_PD'] for row in values])),
                       'paired_mean_HOLD_change': delta, 'paired_mean_TUNE_change': tune_delta,
                       'confirmation_complete': complete, 'eligible_candidate': complete and delta > 0 and tune_delta >= -.0015})
    c.write(out / 'results.json', rows)
    c.write(out / 'summary.json', {'confirmation_requested': confirm, 'groups': groups,
        'teacher_seed_fixed': 123460, 'teacher_retrained': False, 'HOLD_is_independent_test': False,
        'base_mean_HOLD': c.panel.read_json(PIN)['mean_HOLD'], 'serving_pointers_changed': False})


def verify(args):
    parent.baseline_replay(args.out)
    graph_manifest = c.panel.read_json(args.out / 'graph/manifest.json')
    for name, digest in graph_manifest['sha256'].items():
        assert c.base.sha(args.out / 'graph' / name) == digest
    for row in c.panel.read_json(args.out / 'source_receipts.json')['files']:
        assert c.base.sha(args.out / row['path']) == row['sha256']
    ctx = context(args.out); rows = c.panel.read_json(args.out / 'results.json')
    for row in rows:
        assert ctx['hashes'] == row['input_artifact_hashes']
        folder = args.out / 'arms' / row['arm']
        assert c.base.sha(folder / 'model.pt') == row['checkpoint_sha256']
        assert c.base.sha(folder / 'hold.npz') == row['HOLD_prediction_sha256']
        model = initialize(args.out, row['seed'], row['variant'])
        model.load_state_dict(torch.load(folder / 'model.pt', map_location='cuda', weights_only=True)['state_dict']); model.eval()
        actual, _ = t.s.predict(model, ctx, .2, 4.)
        for split in SPLITS:
            for key, value in c.load(folder / (split + '.npz')).items():
                np.testing.assert_array_equal(actual[split][key], value)
    c.write(args.out / 'runner_verification.json', {'verified': True, 'maximum_absolute_error': 0.,
        'new_arms_replayed': len(rows), 'parent_checkpoint_predictions_exact': True,
        'baseline_canonical_training_tensor_exact': any(row['baseline_fresh_training_exact'] for row in rows),
        'all_base_input_hashes_unchanged': True, 'source_commit': os.environ['GITHUB_SHA'],
        'github_run_id': os.environ['GITHUB_RUN_ID']})
    print('STAGED_VERIFIED', len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('restore', 'build_graph', 'preflight', 'arm', 'verify'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--seed', type=int, default=123460)
    args = parser.parse_args()
    t.s.a.b.guard(); c.base.seed_all(123460); d.PRESERVE_QUERY_CORE = True
    c.a.frozen.representations = representations
    globals()[args.phase](args)


if __name__ == '__main__':
    main()
