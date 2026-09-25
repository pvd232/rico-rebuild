"""The agreed five-arm GRN repair, using existing Viper Cloud producer artifacts.

Standalone execution with explicit YAML receipts and immutable Viper publication.
Only grn_ppr_src changes; the accepted model and all source artifacts are read-only.
"""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import scipy.sparse as sp
import torch
import yaml

from rico.domain import grn_recovery as op
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_ppi_soft_bias as prior
from rico.experiments import graph_augmented_grouped_ridge as g
from rico.experiments import prior_root_cause_audit as audit

PLAN = Path('experiments/grn_recovery/execution_plan.v1.yaml')
ARMS = ('historical', 'restart_only', 'ppi_only', 'ppi_joung', 'ppi_shuffled_joung')
SEEDS = base.SEEDS
PPI_SHA = 'c5d280dcdafed133e5438bd20599b3a9eef64fad28a2085148fa4884c5e591f2'
JOUNG_SHA = 'c1bfa7e97b2237957434e1fa74eb0ae51eaac300662d7da44d23bb6e40e78388'
GRN_SHA = '7f10b8ee8fe04e11044db332812dacf81f27789ad6bb1076aa3b97cac9ecb65c'
BUCKET = 'mantra-mlfg-prod-uscentral1-8e7a'


def read(p):
    return json.loads(Path(p).read_text())


def code():
    return {**g.code(), str(Path(op.__file__)): base.sha(Path(op.__file__)),
            str(Path(audit.__file__)): base.sha(Path(audit.__file__)), str(Path(__file__)): base.sha(Path(__file__)),
            str(PLAN): base.sha(PLAN)}


def hashes(root):
    return {str(p.relative_to(root)): base.sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.suffix not in ('.log', '.pyc', '.tmp')
            and '__pycache__' not in p.parts and 'verification_workspace' not in p.parts
            and p.name != 'cloud_snapshot.ref.json'}


def feature_stats(matrix, embedding):
    x = matrix.detach().cpu().numpy()
    singular = np.linalg.svd(embedding.astype(np.float64), compute_uv=False)
    prob = singular ** 2 / max(float(np.sum(singular ** 2)), 1e-30)
    nz = prob > 0
    return {'shape': list(embedding.shape), 'finite': bool(np.isfinite(embedding).all()),
            'uncompressed_nonzeros': int(np.count_nonzero(x)),
            'uncompressed_nonzero_rows': int(np.count_nonzero(np.any(x != 0, axis=1))),
            'uncompressed_frobenius': float(np.linalg.norm(x.astype(float))),
            'embedding_frobenius': float(np.linalg.norm(embedding.astype(float))),
            'embedding_absmax': float(np.abs(embedding).max()),
            'embedding_nonzero_rows': int(np.count_nonzero(np.any(embedding != 0, axis=1))),
            'numerical_rank_relative_1e6': int(np.sum(singular > singular.max(initial=0) * 1e-6)),
            'effective_energy_rank': float(np.exp(-np.sum(prob[nz] * np.log(prob[nz])))) if np.any(nz) else 0.}


def fixed_blocks(data, hold):
    catalog = base.load_gene_catalog(data['paths']['catalog'])
    ids = np.asarray([x.hgnc_id for x in catalog.genes])
    lookup = {x: i for i, x in enumerate(ids)}
    rows = {s: np.asarray([lookup[i] for i in axis]) for s, axis in
            [('fit', data['ids']), ('tune', data['tune_ids']), ('hold', hold['ids'])]}
    if len(ids) != 2057 or len(set(np.concatenate(list(rows.values())).tolist())) != 2057:
        raise ValueError('gene partition does not match the frozen original universe')
    blocks = {}
    for name in base.NAMES:
        b = base.load_prior_build(data['paths'][name], catalog=catalog)
        np.testing.assert_array_equal(b.hgnc_ids, ids)
        blocks[name] = np.asarray(b.matrix, dtype=np.float32).copy()
    return blocks, rows, ids


def external_features(work, baseline_blocks, baseline_ids, write=True):
    """Recompute from checksum-pinned native inputs, with no response labels."""
    work.mkdir(parents=True, exist_ok=True)
    inputs = audit.Inputs(work)
    _, diff = audit.modules(work)
    ps = inputs.array('compress_ppi_spectral', 'ppi_spectral')
    gf = inputs.array('build_gene_family')
    js = inputs.array('build_joung_tfatlas')
    cached = {v: inputs.array('build_multiplex_graph_diffusion', name)
              for v, name in [('src', 'ppr_src'), ('sink', 'ppr_snk'), ('ripple', 'ripple')]}
    native_catalog = base.load_gene_catalog(inputs.get('build_k562_gene_catalog', 'gene_catalog'))
    np.testing.assert_array_equal([x.hgnc_id for x in native_catalog.genes], baseline_ids)
    for z in [ps, gf, js, *cached.values()]:
        np.testing.assert_array_equal(z['hgnc_ids'], baseline_ids)
    if inputs.used['build_joung_tfatlas/prior']['identity']['sha256'] != JOUNG_SHA:
        raise ValueError('unexpected Joung source')
    if inputs.used['build_multiplex_graph_diffusion/ppr_src']['identity']['sha256'] != GRN_SHA:
        raise ValueError('unexpected accepted GRN source')
    # Baseline provenance is an assertion, not an inference from similar names.
    np.testing.assert_array_equal(cached['src']['E'], baseline_blocks['grn_ppr_src'])
    edge_path = inputs.get('build_ppi_union', 'edges')
    if base.sha(edge_path) != PPI_SHA:
        raise ValueError('unexpected corrected physical PPI archive')
    n = len(baseline_ids)
    with np.load(edge_path, allow_pickle=False) as z:
        a, b = z['row_a'].astype(int), z['row_b'].astype(int)
    good = (a >= 0) & (b >= 0) & (a < n) & (b < n) & (a != b)
    physical = np.zeros((n, n), np.float32)
    physical[a[good], b[good]] = 1
    physical[b[good], a[good]] = 1
    if np.count_nonzero(physical) != 2 * 93608:
        raise ValueError('corrected original PPI edge count drift')
    magnitude = np.abs(js['E']).astype(np.float32)
    null, null_receipt = op.rewire_directed(magnitude, seed=71817)
    torch.set_num_threads(4)
    prior.precise()
    ppi = prior.tensor(physical); joung = prior.tensor(magnitude)
    restarts = {'src': diff.compute_homology_restart_matrix(gf['E'], joung.sum(1) == 0, top_k=10, device='cuda'),
                'sink': diff.compute_homology_restart_matrix(gf['E'], joung.sum(0) == 0, top_k=10, device='cuda')}
    restart_hashes = {v: base.digest(r.cpu().numpy()) for v, r in restarts.items()}
    gram = prior.tensor(ps['E'] @ ps['E'].T)
    old_joint = diff.build_multiplex_adjacency(gram, joung, beta=.5)
    old_reverse = diff.build_multiplex_adjacency(gram.T, joung.T, beta=.5)
    historic_dense = {'src': diff.compute_closed_form_ppr(old_joint, .15, 30, restarts['src']),
                      'sink': diff.compute_closed_form_ppr(old_reverse, .15, 30, restarts['sink']),
                      'ripple': diff.compute_closed_form_ripple(.5 * (old_joint + old_joint.T), 4, .5)}
    outputs = {}; diagnostics = {}; transitions = {}
    for name in ARMS:
        operator_diag = {}
        if name == 'historical':
            matrices = historic_dense
        elif name == 'restart_only':
            matrices = {'src': .15 * restarts['src'], 'sink': .15 * restarts['sink'], 'ripple': torch.zeros_like(ppi)}
        else:
            regulatory = torch.zeros_like(joung) if name == 'ppi_only' else (joung if name == 'ppi_joung' else prior.tensor(null))
            forward, fd = op.transition(ppi, regulatory)
            reverse, rd = op.transition(ppi.T, regulatory.T)
            src, sd = op.propagate(forward, restarts['src'])
            sink, sk = op.propagate(reverse, restarts['sink'])
            matrices = {'src': src, 'sink': sink, 'ripple': op.ripple(forward)}
            operator_diag = {'forward_transition': fd, 'reverse_transition': rd, 'source_ppr': sd, 'sink_ppr': sk}
            transitions[name] = {'src': forward.cpu().numpy(), 'sink': reverse.cpu().numpy()}
        outputs[name] = {}; views = {}
        for view, matrix in matrices.items():
            emb = diff.randomized_svd_projection(matrix, dim=256, seed=42)
            if name == 'historical':
                np.testing.assert_array_equal(emb, cached[view]['E'])
            if not np.isfinite(emb).all():
                raise ValueError('nonfinite embedding')
            outputs[name][view] = emb
            views[view] = feature_stats(matrix, emb)
            if write:
                np.savez_compressed(work / f'{name}_{view}.npz', E=emb, mask=np.any(emb != 0, axis=1), hgnc_ids=baseline_ids)
        diagnostics[name] = {'views': views, 'operators': operator_diag, 'restart_hashes': restart_hashes}
        base.log('GRN_REPAIR_OPERATOR', {'arm': name, **diagnostics[name]})
        if name not in ('historical', 'restart_only'):
            del forward, reverse, src, sink, matrices
    for view, r in restarts.items():
        if base.digest(r.cpu().numpy()) != restart_hashes[view]:
            raise AssertionError('shared restart changed')
    if write:
        for name, directions in transitions.items():
            for direction, m in directions.items():
                sp.save_npz(work / f'{name}_{direction}_transition.npz', sp.csr_matrix(m))
        for view, r in restarts.items():
            sp.save_npz(work / f'original_{view}_restart.npz', sp.csr_matrix(r.cpu().numpy()))
        sp.save_npz(work / 'physical_ppi.npz', sp.csr_matrix(physical))
        np.savez_compressed(work / 'joung_evidence_and_null.npz', signed_response=js['E'], magnitude=magnitude, shuffled_magnitude=null, hgnc_ids=baseline_ids)
        base.save_json(work / 'operator_diagnostics.json', diagnostics)
        base.save_json(work / 'rewiring.json', null_receipt)
        base.save_json(work / 'source_contract.json', {'native_sources': inputs.used, 'ppi_unique_undirected_edges': 93608,
            'axis_sha256': base.digest(baseline_ids), 'historical_src_sink_ripple_exact': True,
            'baseline_grn_values_equal_native_source': True, 'restart_hashes': restart_hashes,
            'ppi_rule': 'original catalog row_a/row_b; valid nonself endpoints; binary symmetrized duplicate collapse; original mapping unchanged',
            'global_identifier_repair_applied': False, 'ppi_compression_recomputed': False,
            'accepted_other_priors_changed': False, 'native_projection_code_sha256': base.sha(Path(diff.__file__)),
            'new_public_data_downloaded': False, 'benchmark_response_arrays_used': False})
    del historic_dense, old_joint, old_reverse, gram, ppi, joung, restarts, transitions
    gc.collect(); torch.cuda.empty_cache()
    return outputs, diagnostics, null_receipt


def family_pack(data, hold, blocks, rows, grn, historical=False):
    if historical:
        pack = {'fit': data['fit'][:,128:].copy(), 'tune': data['tune'][:,128:].copy(), 'hold': hold['family'].copy()}
        all_z = np.empty((2057, 64), np.float32)
        for split in rows:
            all_z[rows[split]] = pack[split]
        pack['all_identity'] = all_z
        return pack
    parts = [grn if name == 'grn_ppr_src' else blocks[name] for name in base.NAMES]
    raw = np.concatenate(parts, axis=1)
    widths = {name: a.shape[1] for name, a in zip(base.NAMES, parts)}
    augmented = base._standardize_family64_sources({'fit': raw[rows['fit']], 'all': raw})
    return g.descriptors(g.regression(augmented, None, g.target(data), widths, None), rows)


def prepare(out):
    if (out / 'prepared.json').exists():
        check_prepared(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    base.save_json(out / 'unit_checks.json', op.unit_checks('cuda'))
    data = base.load_inputs(); hold = prior.load_hold_inputs(data)
    blocks, rows, ids = fixed_blocks(data, hold)
    frozen_blocks = {k: base.digest(v) for k, v in blocks.items()}
    shutil.copy2(PLAN, out / 'execution_plan.yaml')
    outputs, diagnostics, null_receipt = external_features(out / 'features', blocks, ids)
    # Refit the unchanged raw priors as a tolerance-qualified arithmetic check.
    rep = family_pack(data, hold, blocks, rows, blocks['grn_ppr_src'])
    replay = {}
    for split, reference in [('fit', data['fit'][:,128:]), ('tune', data['tune'][:,128:]), ('hold', hold['family'])]:
        np.testing.assert_allclose(rep[split], reference, rtol=3e-4, atol=3e-4)
        replay[split] = audit.compare(rep[split], reference)
    records = []
    for name in ARMS:
        pack = family_pack(data, hold, blocks, rows, outputs[name]['src'], historical=name == 'historical')
        for s in ('fit', 'tune', 'hold'):
            if not np.isfinite(pack[s]).all():
                raise ValueError('invalid identity')
        path = out / f'{name}_family64.npz'
        np.savez_compressed(path, **pack, ids=ids, fit_ids=data['ids'], tune_ids=data['tune_ids'], hold_ids=hold['ids'])
        records.append({'name': name, 'path': str(path), 'sha256': base.sha(path), 'config': {'name': name, 'cached': name == 'historical'}})
    if frozen_blocks != {k: base.digest(v) for k, v in blocks.items()}:
        raise AssertionError('raw inputs mutated')
    spec = {'schema': 'rico.grn-recovery.executed-spec.v1', 'run_id': os.environ.get('GITHUB_RUN_ID'),
            'commit': os.environ.get('GITHUB_SHA'), 'plan_sha256': base.sha(PLAN), 'code': code(),
            'inputs': data['manifest'], 'fixed_prior_array_hashes': frozen_blocks,
            'ridge_target64_sha256': base.sha(g.TARGET_SOURCE), 'graph_universe': 2057,
            'arms': ARMS, 'seeds': SEEDS, 'models': 15, 'sole_changed_feature': 'grn_ppr_src',
            'source_contract_sha256': base.sha(out/'features/source_contract.json'),
            'historical_identity_refit_arithmetic': replay, 'paired_training': 'unchanged full-FIT donor KL; 90 updates; same paired initialization',
            'heldout_scoring': 'deployment-routed predicted control and gene shift; no observed query state',
            'restart_only_scaling': 'alpha times original restart, matching prior root-cause diagnostic',
            'selection': 'original TUNE checkpoint and retrieval grid; all arms receive frozen HOLD scoring',
            'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': str(torch.__version__),
                        'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0),
                        'environment': {k: os.environ.get(k) for k in ('CUBLAS_WORKSPACE_CONFIG','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTORCH_CUDA_ALLOC_CONF')}},
            'provenance_mode': 'standalone YAML execution receipt, original native Viper source refs, immutable Viper output snapshot',
            'native_viper_stage_execution': False, 'promotion': False}
    (out / 'resolved_spec.yaml').write_text(yaml.safe_dump(spec, sort_keys=False))
    base.save_json(out / 'prepared.json', {'records': records, 'code': code(), 'inputs': data['manifest'],
                    'artifact_hashes': hashes(out), 'benchmark_hold_truth_arrays_decoded': 0})
    base.log('GRN_REPAIR_PREPARED', {'arms': ARMS, 'models': 15, 'historical_views_exact': True})


def check_prepared(out):
    p = read(out / 'prepared.json'); data = base.load_inputs()
    if p['code'] != code() or p['inputs'] != data['manifest']:
        raise ValueError('code or input drift')
    for rel, digest in p['artifact_hashes'].items():
        if base.sha(out / rel) != digest:
            raise ValueError('prepared artifact drift: ' + rel)
    return p, data, prior.load_hold_inputs(data)


def train(out):
    prepared, data, hold = check_prepared(out)
    if (out / 'freeze.json').exists():
        check_frozen(out)
        return
    records = []; start = time.time()
    for feature in prepared['records']:
        d = g.make_tensors(data, hold, Path(feature['path']))
        for seed in SEEDS:
            saved = out / str(seed) / (feature['name'] + '.json')
            if saved.exists():
                r = read(saved); r = {k: v for k, v in r.items() if k not in ('history', 'searches')}
                if r['family_path'] != feature['path'] or base.sha(Path(r['checkpoint_path'])) != r['checkpoint_sha256']:
                    raise ValueError('resume mismatch')
            else:
                r = g.train_one(data, d, out, seed, feature['config'], feature['path'])
            records.append(r); base.save_json(out / 'partial_tune.json', records)
    for seed in SEEDS:
        if len({r['initial_state_sha256'] for r in records if r['seed'] == seed}) != 1:
            raise ValueError('unpaired initialization')
    if len(records) != 15:
        raise ValueError('incomplete experiment')
    means = {name: float(np.mean([r['policy']['tune_pd'] for r in records if r['name'] == name])) for name in ARMS}
    base.save_json(out / 'freeze.json', {'records': records, 'mean_tune': means, 'tune_selected_arm': max(means, key=means.get),
        'prepared_sha256': base.sha(out / 'prepared.json'), 'code': code(), 'inputs': data['manifest'],
        'checkpoint_files': {str(Path(r['checkpoint_path']).relative_to(out)): r['checkpoint_sha256'] for r in records},
        'seconds': time.time() - start, 'benchmark_hold_truth_arrays_decoded': 0})
    base.log('GRN_REPAIR_FROZEN', {'models': 15, 'mean_tune': means})


def check_frozen(out):
    _, data, hold = check_prepared(out)
    f = read(out / 'freeze.json')
    if f['prepared_sha256'] != base.sha(out / 'prepared.json') or f['code'] != code() or f['inputs'] != data['manifest']:
        raise ValueError('freeze contract changed')
    for rel, digest in f['checkpoint_files'].items():
        if base.sha(out / rel) != digest:
            raise ValueError('checkpoint changed')
    return f, data, hold


def predict(out):
    frozen, data, hold = check_frozen(out)
    if (out / 'prediction_manifest.json').exists():
        check_predictions(out)
        return
    records = []
    for r in frozen['records']:
        d = g.make_tensors(data, hold, Path(r['family_path'])); model = g.load_model(r)
        folder = out / str(r['seed']); name = r['name']
        tune = base.correlation(prior.predict(model, d, 'tune', r['policy'], 0., False), d['truth']).cpu().numpy()
        with np.load(folder / (name + '_tune.npz')) as z:
            np.testing.assert_allclose(tune, z['scores'], rtol=0, atol=1e-7)
        prediction = prior.predict(model, d, 'hold', r['policy'], 0., False).cpu().numpy()
        path = folder / (name + '_prediction.npz')
        np.savez_compressed(path, prediction=prediction, perts_hold=hold['axis'], response_gene_ids=hold['genes'])
        records.append({'name': name, 'seed': r['seed'], 'path': str(path), 'sha256': base.sha(path)})
    base.save_json(out / 'prediction_manifest.json', {'freeze_sha256': base.sha(out / 'freeze.json'), 'records': records,
        'benchmark_hold_truth_arrays_decoded': 0})
    base.log('GRN_REPAIR_PREDICTIONS_FROZEN', {'models': len(records)})


def check_predictions(out):
    m = read(out / 'prediction_manifest.json')
    if m['freeze_sha256'] != base.sha(out / 'freeze.json'):
        raise ValueError('prediction selection changed')
    for r in m['records']:
        if base.sha(Path(r['path'])) != r['sha256']:
            raise ValueError('prediction changed')
    return m


def score(out):
    frozen, data, hold = check_frozen(out); check_predictions(out)
    if (out / 'summary.json').exists():
        return
    truth = prior.truth_hold(data, hold); results = []; vectors = {}
    for r in frozen['records']:
        folder = out / str(r['seed']); name = r['name']
        with np.load(folder / (name + '_prediction.npz')) as z:
            prediction = z['prediction'].copy()
        scores = base.correlation(prior.tensor(prediction), prior.tensor(truth)).cpu().numpy()
        np.testing.assert_allclose(scores, prior.corr64(prediction, truth), rtol=0, atol=5e-7)
        pd = float(scores.mean())
        if name == 'historical' and r['seed'] == SEEDS[0] and abs(pd - .5707383155822754) > 1e-7:
            raise ValueError('canonical HOLD baseline drift')
        np.savez_compressed(folder / (name + '_hold_scores.npz'), scores=scores, perts_hold=hold['axis'])
        row = {'name': name, 'seed': r['seed'], 'tune_pd': r['policy']['tune_pd'], 'hold_pd': pd, 'policy': r['policy']}
        results.append(row); vectors.setdefault(name, []).append(scores.astype(float)); base.log('GRN_REPAIR_HOLD', row)
    aggregate = []
    for name in ARMS:
        rr = [r for r in results if r['name'] == name]
        aggregate.append({'name': name, 'canonical_tune': rr[0]['tune_pd'], 'mean_tune': float(np.mean([r['tune_pd'] for r in rr])),
            'canonical_hold': rr[0]['hold_pd'], 'mean_hold': float(np.mean([r['hold_pd'] for r in rr])),
            'per_seed_hold': [r['hold_pd'] for r in rr], 'epochs': [r['policy']['epoch'] for r in rr]})
    pairs = [(a, 'historical') for a in ARMS[1:]] + [('ppi_only', 'restart_only'), ('ppi_joung', 'ppi_only'), ('ppi_joung', 'ppi_shuffled_joung')]
    ix = np.random.default_rng(718).integers(0, len(truth), size=(10000, len(truth))); contrasts = []
    for a, b in pairs:
        delta = np.stack(vectors[a]) - np.stack(vectors[b]); mean = delta.mean(0)
        contrasts.append({'candidate': a, 'reference': b, 'mean_hold_delta': float(mean.mean()),
            'per_seed_delta': delta.mean(1).tolist(), 'conditional_95pct_interval': np.quantile(mean[ix].mean(1), [.025,.975]).tolist()})
    summary = {'run_id': os.environ.get('GITHUB_RUN_ID'), 'commit': os.environ.get('GITHUB_SHA'), 'aggregate': aggregate,
        'seed_results': results, 'contrasts': contrasts, 'tune_selected_arm': frozen['tune_selected_arm'], 'models': 15,
        'hold_evaluated': True, 'promoted': False, 'qualification': 'paired perturbation bootstrap conditional on fixed models; repeatedly used developmental HOLD',
        'freeze_sha256': base.sha(out / 'freeze.json'), 'prediction_manifest_sha256': base.sha(out / 'prediction_manifest.json')}
    base.save_json(out / 'summary.json', summary)
    base.log('GRN_REPAIR_SUMMARY', {k:v for k,v in summary.items() if k != 'seed_results'})


def verify(out):
    frozen, data, hold = check_frozen(out); check_predictions(out)
    blocks, rows, ids = fixed_blocks(data, hold)
    features, _, null = external_features(out / 'verification_workspace', blocks, ids, write=False)
    for name in ARMS:
        for view in ('src', 'sink', 'ripple'):
            with np.load(out / 'features' / f'{name}_{view}.npz') as z:
                np.testing.assert_array_equal(features[name][view], z['E'])
        pack = family_pack(data, hold, blocks, rows, features[name]['src'], historical=name == 'historical')
        with np.load(out / (name + '_family64.npz')) as z:
            for k,v in pack.items():
                np.testing.assert_array_equal(v,z[k])
    if null != read(out / 'features/rewiring.json'):
        raise ValueError('null replay changed')
    truth = prior.truth_hold(data, hold)
    for r in frozen['records']:
        d = g.make_tensors(data, hold, Path(r['family_path'])); model = g.load_model(r)
        prediction = prior.predict(model, d, 'hold', r['policy'], 0., False).cpu().numpy()
        folder = out / str(r['seed']); name = r['name']
        with np.load(folder / (name + '_prediction.npz')) as z:
            np.testing.assert_array_equal(prediction, z['prediction'])
        with np.load(folder / (name + '_hold_scores.npz')) as z:
            np.testing.assert_allclose(prior.corr64(prediction, truth), z['scores'], rtol=0, atol=5e-7)
    summary = read(out / 'summary.json')
    text = ['# GRN mechanical recovery: completed paired comparison', '',
            f"Actions run {summary['run_id']}; commit {summary['commit']}.", '',
            '| Arm | Mean TUNE | Canonical HOLD PD | Mean HOLD PD |', '|---|---:|---:|---:|']
    for r in summary['aggregate']:
        text.append(f"| {r['name']} | {r['mean_tune']:.9f} | {r['canonical_hold']:.9f} | {r['mean_hold']:.9f} |")
    text += ['', 'Only the GRN-source feature changes. Other prior arrays, response basis, control prediction, gene shift, full FIT donor bank and asymmetric KL training remain fixed.',
        'The original source, sink and ripple features were regenerated exactly from their native cloud inputs. The baseline adapter checkpoint tensors reproduce exactly across all three seeds. Original unchanged-prior ridge reconstruction was checked separately within its predeclared arithmetic tolerance.',
        'All repaired graph controls use the same original restart distributions. Physical PPI is the recorded corrected binary graph, without further mapping repair or node expansion. Ordinary transitions reject negative inputs and normalize by actual row mass, with numerical self loops only on fully dangling nodes.',
        'Thirty finite PPR iterations are retained; fixed-point residuals are reported. Source, sink and ripple are separately rebuilt and diagnosed, but only source is passed to the predictive model. The shuffled Joung graph preserves every named in/out degree and uses one fixed finite rewiring chain.',
        'Five feature configurations and 15 checkpoint predictions replay exactly. Every configuration receives TUNE-selected HOLD evaluation. Nothing was promoted.',
        'Full operator diagnostics, per-seed HOLD, paired bootstrap intervals, native input identities, YAML plan/execution receipt and frozen policies accompany this report.',
        'This completes the first mechanical repair comparison only. The separate curated-versus-raw-Joung-response-signature experiment is not part of these results.']
    (out / 'report.md').write_text('\n'.join(text) + '\n')
    receipt = {'status': 'verified', 'source_sink_ripple_feature_arrays_replayed': 15, 'identity_packs_replayed': 5,
        'models_replayed': 15, 'feature_and_prediction_arrays_exact': True, 'directed_rewire_replayed': True,
        'independent_numpy_float64_scoring': True, 'historical_model_state_exact_all_seeds': True,
        'summary_sha256': base.sha(out / 'summary.json'), 'code': code(), 'promoted': False,
        'native_viper_stage_execution': False}
    base.save_json(out / 'verified_receipt.json', receipt)
    base.log('GRN_REPAIR_VERIFIED', receipt)


def publish(out):
    from viper._cloud import ViperCloudDestination, manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    check_frozen(out); check_predictions(out)
    receipt = read(out / 'verified_receipt.json')
    if receipt['summary_sha256'] != base.sha(out / 'summary.json'):
        raise ValueError('verified results changed')
    provider = GcsProvider(out, BUCKET)
    prefix = 'experiments/grn_recovery/first_comparison/' + str(read(out / 'summary.json')['run_id']) + '/'
    files = []; sources = {}
    for rel, digest in hashes(out).items():
        path = out / rel
        identity = SnapshotFileRef(path=prefix + rel, sha256=digest, bytes=path.stat().st_size)
        files.append(identity); sources[identity.path] = path
    payload = {'schema': 'rico.grn-recovery.publication.v1', 'native_viper_stage_execution': False,
               'files': [f.model_dump(mode='json') for f in files], 'accepted_model_modified': False}
    raw = (json.dumps(payload,sort_keys=True,separators=(',',':')) + '\n').encode()
    import hashlib
    ident = SnapshotFileRef(path=prefix+'publication_manifest.json', sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    files.append(ident); sources[ident.path] = raw
    snapshot = provider.publish_revision(destination=ViperCloudDestination(owner='pvd232', workspace='rico_rebuild'),
        revision=manifest_revision(tuple(files)), sources=sources, files=tuple(files))
    for item in files:
        provider.verify_file(provider.file_ref(snapshot,item.path),item)
    if provider.fetch(provider.file_ref(snapshot,ident.path)) != raw:
        raise ValueError('publication manifest mismatch')
    result = {'snapshot': snapshot.model_dump(mode='json'), 'manifest': ident.model_dump(mode='json'),
              'file_count': len(files), 'all_cloud_files_verified': True, 'native_viper_stage_execution': False,
              'accepted_model_modified': False}
    base.save_json(out / 'cloud_snapshot.ref.json', result); base.log('GRN_REPAIR_PUBLISHED', result)


def main():
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=('prepare','train','predict','score','verify','publish'))
    p.add_argument('--output', required=True, type=Path); a = p.parse_args(); globals()[a.phase](a.output)


if __name__ == '__main__':
    main()
