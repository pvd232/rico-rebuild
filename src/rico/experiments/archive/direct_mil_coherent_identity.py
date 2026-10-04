"""One source-owned identity, with complete external support, for every MIL head.

Execute only on the Actions L4. Source construction is label-free; ridge,
response-conditioned teacher and student fitting use FIT only. There is no
legacy biological embedding, PPI append, or hidden alternate similarity input.
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_identity_train as t
from rico.experiments.archive import direct_mil_identity_regularized as old

c, a, d, s, R = t.c, t.a, t.d, t.s, t.R
NF = 1427
ALPHAS = (2., 20., 200.)
BLOCKS = ('family', 'domain', 'localization', 'reactome', 'sequence',
          'physical_neighbors', 'go_annotations', 'complex_neighbors', 'regulatory_neighbors')


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.link(src, dst)


def read_sources(out):
    """Preserve all globally resolved neighbor columns; never target/top-k prune."""
    cloud = c.panel.read_json(a.GLOBAL / 'cloud_snapshot.ref.json')
    assert cloud['all_cloud_files_verified'] and cloud['snapshot']['revision'] == a.GLOBAL_REV
    manifest = {r['relative_path']: r for r in cloud['files']}
    receipts = []

    def get(name):
        src = a.GLOBAL / name
        assert c.base.sha(src) == manifest[name]['sha256'], name
        dst = out / 'sources/global' / name
        link(src, dst)
        receipts.append({'relative_path': str(dst.relative_to(out)), 'sha256': c.base.sha(dst),
                         'upstream': manifest[name], 'snapshot': cloud['snapshot']})
        return dst

    catalog = c.panel.read_json(get('full_catalog.json'))['genes']
    assert len(catalog) > 40000
    get('identifier_policy.json')
    ids = np.asarray([g['hgnc_id'] for g in catalog])
    global_row = {str(h): i for i, h in enumerate(ids)}
    symbols = {g['symbol'].upper(): i for i, g in enumerate(catalog)}
    for i, g in enumerate(catalog):
        for alias in g['aliases']:
            assert symbols.get(alias.upper(), i) == i
            symbols[alias.upper()] = i
    source = c.panel.read_json(get('source_manifest.json'))
    upstream = c.panel.read_json(get('upstream_source_manifest.json'))

    def raw(rec, filename):
        src = Path(rec.get('materialized_path') or rec['local'])
        assert c.base.sha(src) == rec['identity']['sha256']
        dst = out / 'sources/raw' / filename
        link(src, dst)
        receipts.append({'relative_path': str(dst.relative_to(out)), 'sha256': c.base.sha(dst), 'upstream': rec})
        return dst

    primitive = c.load(out / 'inputs/features.npz')
    names, targets = primitive['names'], primitive['hgnc_ids']
    axis = {str(h): i for i, h in enumerate(targets)}
    assert len(axis) == 2057
    inverse = np.array([axis.get(str(h), -1) for h in ids])
    target_global = np.array([global_row[str(h)] for h in targets])
    vocabulary, blocks, details = {}, {}, {}
    for name in BLOCKS[:5]:
        blocks[name] = primitive[name]
        vocabulary[name] = np.asarray(['ESMC_' + str(i) for i in range(blocks[name].shape[1])]) if name == 'sequence' else c.load(out / 'inputs/vocabulary.npz')[name]

    docs = json.loads(raw(source['download_hgnc_complete_set/source'], 'hgnc.json').read_text())['response']['docs']
    accs = defaultdict(set)
    for row in docs:
        for acc in row.get('uniprot_ids', []):
            accs[acc].add(row['hgnc_id'])
    acc_id = {u: next(iter(v)) for u, v in accs.items() if len(v) == 1}
    go = defaultdict(set)
    for name in sorted(manifest):
        if not (name.startswith('uniprot_sources/') and name.endswith('.tsv')):
            continue
        with get(name).open() as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                h = acc_id.get(row['Entry'])
                if h not in axis:
                    continue
                for field in ('Gene Ontology (molecular function)', 'Gene Ontology (biological process)', 'Gene Ontology (cellular component)'):
                    for term in re.findall(r'GO:\d+', row[field]):
                        go[term].add(axis[h])
    blocks['go_annotations'], vocabulary['go_annotations'] = a.binary_features(go, len(axis))

    physical = np.zeros((len(axis), len(ids)), np.bool_)
    complex_profile = np.zeros_like(physical)
    physical_sources = []
    for j, provider in enumerate(('biogrid', 'intact', 'huri', 'apid', 'complex_portal', 'comppi_interactions')):
        z = c.load(get(f'edges_{j}.npz'))
        ix, jx = z['a'], z['b']
        valid = (ix >= 0) & (jx >= 0) & (ix < len(ids)) & (jx < len(ids)) & (ix != jx)
        ix, jx = ix[valid], jx[valid]
        matrix = complex_profile if provider == 'complex_portal' else physical
        left, right = inverse[ix], inverse[jx]
        keep = left >= 0; matrix[left[keep], jx[keep]] = True
        keep = right >= 0; matrix[right[keep], ix[keep]] = True
        physical_sources.append({'provider': provider, 'globally_resolved_records': len(ix),
                                 'target_incident_records': int(((left >= 0) | (right >= 0)).sum())})

    corum = raw(upstream['download_corum_complexes/source'], 'corum.rdf.gz')
    root = ET.fromstring(gzip.open(corum, 'rb').read())
    rid, about, resource = ('{http://www.w3.org/1999/02/22-rdf-syntax-ns#}' + x for x in ('ID', 'about', 'resource'))
    elements = {(e.attrib.get(rid) or e.attrib.get(about)).removeprefix('#'): e for e in root.iter() if e.attrib.get(rid) or e.attrib.get(about)}
    refs, direct = {}, {}
    for key, element in elements.items():
        refs[key] = {v.removeprefix('#') for e in element.iter() if (v := e.attrib.get(resource)) is not None}
        direct[key] = {acc_id[u] for u in re.findall(r'(?<![A-Z0-9])([A-Z0-9]{6,10})(?![A-Z0-9])', ET.tostring(element, encoding='unicode')) if u in acc_id}
    def members(key, active=frozenset()):
        if key in active:
            return set()
        result = set(direct.get(key, ()))
        for ref in refs.get(key, ()):
            result.update(members(ref, active | {key}))
        return result
    complex_receipts = []
    for key, element in sorted(elements.items()):
        if element.tag.rsplit('}', 1)[-1] != 'Complex':
            continue
        all_members = members(key)
        if not 2 <= len(all_members) <= 200:
            continue
        rows = sorted(axis[h] for h in all_members if h in axis)
        cols = sorted(global_row[h] for h in all_members if h in global_row)
        if rows:
            complex_profile[np.ix_(rows, cols)] = True
            complex_receipts.append({'complex': key, 'global_members': sorted(all_members), 'target_rows': rows})
    physical[np.arange(len(axis)), target_global] = False
    complex_profile[np.arange(len(axis)), target_global] = False
    for name, matrix in [('physical_neighbors', physical), ('complex_neighbors', complex_profile)]:
        cols = np.flatnonzero(matrix.any(0))
        blocks[name] = matrix[:, cols].astype(np.float32)
        vocabulary[name] = ids[cols]
        details[name] = {'support_columns_outside_target_genes': int((inverse[cols] < 0).sum()),
                         'target_rows_with_external_neighbors': int(matrix[:, inverse < 0].any(1).sum()),
                         'edges_to_target_genes': int(matrix[:, target_global].sum()),
                         'edges_to_all_genes': int(matrix.sum())}
    del physical, complex_profile, root, elements, refs, direct
    c.write(out / 'sources/corum_memberships.json', complex_receipts)

    grn_manifest = c.panel.read_json(t.SOURCE / 'source_receipts.json')
    signs, evidence = defaultdict(set), defaultdict(list)
    for label in ('signed', 'unsigned'):
        path = t.SOURCE / 'raw/grn' / (label + '_edges.json')
        rec = next(r for r in grn_manifest if r.get('local') == str(path))
        assert rec['snapshot']['revision'] == a.GRN_REV and c.base.sha(path) == rec['sha256']
        dst = out / 'sources/grn' / path.name
        link(path, dst)
        receipts.append({'relative_path': str(dst.relative_to(out)), 'sha256': rec['sha256'], 'upstream': rec})
        for row in c.panel.read_json(path)['edges']:
            i = symbols.get(str(row['source_gene']).strip().upper())
            j = symbols.get(str(row['target_gene']).strip().upper())
            if i is None or j is None or i == j:
                continue
            if inverse[i] < 0 and inverse[j] < 0:
                continue
            if label == 'signed':
                signs[i, j].add(int(row['sign']))
            evidence[i, j].append(row)
    grn = defaultdict(set)
    for (i, j), rows in evidence.items():
        sign = 'activation' if signs[i, j] == {1} else 'repression' if signs[i, j] == {-1} else 'unsigned'
        if inverse[i] >= 0:
            grn[sign + '/out/' + str(ids[j])].add(int(inverse[i]))
        if inverse[j] >= 0:
            grn[sign + '/in/' + str(ids[i])].add(int(inverse[j]))
    blocks['regulatory_neighbors'], vocabulary['regulatory_neighbors'] = a.binary_features(grn, len(axis))
    details['regulatory_neighbors'] = {'directed_pairs': len(evidence), 'sign_conflicts': sum(len(v) > 1 for v in signs.values()),
                                       'roles': 'One source block with typed incoming/outgoing columns; no repeated GRN embedding.'}
    assert set(blocks) == set(BLOCKS)
    assert all(v.shape[0] == 2057 and v.shape[1] > 0 and np.isfinite(v).all() for v in blocks.values())
    c.save(out / 'inputs/source_blocks.npz', **blocks)
    c.save(out / 'inputs/source_vocabulary.npz', **vocabulary)
    c.write(out / 'sources/receipts.json', receipts)
    c.write(out / 'source_registry.json', {
        'schema_version': 2, 'global_identifier_policy': 'Approved HGNC symbols take precedence; aliases and UniProt accessions must be globally unique.',
        'source_entries': dict(zip(BLOCKS, ['HGNC groups', 'Pfam', 'ComPPI localizations', 'Reactome', 'UniProt sequences / ESMC300M',
            'BioGRID, IntAct, HuRI, APID, ComPPI physical edges merged to one binary neighbor matrix',
            'UniProt GO memberships', 'CORUM + ComplexPortal co-complex neighbor union',
            'DoRothEA + CollecTRI merged directed, signed evidence'])),
        'blocks': {k: {'shape': list(v.shape), 'coverage': int(np.any(v != 0, axis=1).sum()), **details.get(k, {})} for k, v in blocks.items()},
        'physical_provider_receipts': physical_sources,
        'all_perturbation_rows_retained': True, 'global_catalog_size': len(ids), 'top_k_pruning': False,
        'source_duplication_policy': 'A prior has one feature-block entry; provider overlap is merged by edge. No PPI PCA append, PPI diffusion, GO copy, old learned biological vector, or AlphaGenome.',
        'graph_method': 'Complete typed neighbor profiles and GO memberships, fused by FIT response ridge. This experiment is not a neural graph/TxPert result.',
        'raw_rebuild': ['GO memberships', 'CORUM memberships and neighbors', 'curated regulatory neighbors'],
        'verified_derivative_reuse': ['Globally resolved physical/ComplexPortal edges', 'HGNC/Pfam/ComPPI/Reactome primitive features', 'Pinned ESMC sequence features with verified global mapping'],
        'verified_source_vipers': [a.GLOBAL_REV, t.SOURCE_REV, a.GRN_REV],
        'no_unverified_embedding_cache': True, 'source_blocks_sha256': c.base.sha(out / 'inputs/source_blocks.npz'),
        'FIT_response_used_for_source_build': False})
    print('COHERENT_SOURCE_COVERAGE', {k: list(v.shape) for k, v in blocks.items()}, details, flush=True)


def prepare(args):
    d.b.guard(); args.out.mkdir(parents=True, exist_ok=False)
    a.baseline(args.out)
    cloud = c.panel.read_json(t.SOURCE / 'cloud_results.ref.json')
    assert cloud['all_cloud_files_verified'] and cloud['snapshot']['revision'] == t.SOURCE_REV
    assert c.base.sha(t.SOURCE / 'features.npz') == t.FEATURES_SHA
    for name in ('features.npz', 'vocabulary.npz', 'sequence_mapping.json', 'source_registry.json', 'source_receipts.json'):
        link(t.SOURCE / name, args.out / 'inputs' / name)
    axes = c.load(args.out / 'inputs/features.npz')
    desc = c.load(R / 'descriptor.npz')
    np.testing.assert_array_equal(axes['names'], np.concatenate([desc['perts_' + sp] for sp in d.SPLITS]))
    for src, name in [(R / 'response_targets.npz', 'response_targets.npz'), (R / 'models/decoder.npz', 'decoder.npz'),
                      (R / 'models/shifts.npz', 'shifts.npz'), (d.TEACHER / 'bags.npz', 'bags.npz')]:
        link(src, args.out / 'fixed' / name)
    pin = c.panel.read_json(a.PIN)
    assert c.base.sha(args.out / 'fixed/bags.npz') == pin['teacher']['bags_sha256']
    with np.load(R / 'family.npz', allow_pickle=False) as z:
        c.save(args.out / 'fixed/response64_frame.npz', basis=z['rebuilt_target_basis'], mean=z['rebuilt_target_mean'], scale=z['rebuilt_target_scale'])
    read_sources(args.out)
    (args.out / 'code').mkdir()
    c.write(args.out / 'protocol.json', {'source_commit': os.environ['GITHUB_SHA'], 'github_run_id': os.environ['GITHUB_RUN_ID'],
        'population_contract': 'historical_treated_current_controls_v1', 'source_revision': 2,
        'common_identity_width': 64, 'identity_consumers': ['student', 'teacher biological query', 'biological cosine'],
        'penalty_sweep': ALPHAS, 'penalty_definition': 'alpha times source block width per FIT-standardized coordinate; unpenalized response intercept',
        'teacher_epochs': 10, 'student_epochs': [8, 16], 'student_seed': 123460,
        'source_support_fix': 'No target-only graph restriction or top20 pruning; full resolved neighbors and complete GO membership retained.',
        'frozen': ['response basis/frame', 'donor values', 'response training targets', 'cluster control predictor', 'ctrl19/control20', 'gene shift', 'decoder'],
        'no_legacy_biological_embedding': True, 'no_PPI_append': True,
        'selection': 'Maximum deployment TUNE PD across three ridge strengths and checkpoints8/16; freeze all predictions before HOLD.',
        'step03': 'None. Same frozen coefficient decoder and cluster-predicted gene shift as reference; Step02/Step03 columns equal.',
        'FIT_used_for_fitting': True, 'TUNE_used_for_selection_only': True, 'FIT_plus_TUNE_refit': False,
        'HOLD_response_truth_access_before_prediction_freeze': False,
        'fixed_artifact_hashes': {p.name: c.base.sha(p) for p in (args.out / 'fixed').glob('*.npz')},
        'source_blocks_sha256': c.base.sha(args.out / 'inputs/source_blocks.npz'),
        'reference_only_biological_family_archive': {'path': str(R/'family.npz'), 'sha256': c.base.sha(R/'family.npz'),
            'read_keys_only': ['rebuilt_target_basis', 'rebuilt_target_mean', 'rebuilt_target_scale']}})


def normalized_blocks(out):
    for name in BLOCKS:
        with np.load(out / 'inputs/source_blocks.npz', allow_pickle=False) as z:
            x = z[name].astype(np.float64)
        # Row scale followed by FIT column scale; missing rows remain known zeros
        # before centering. No TUNE/HOLD moments or label use.
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        mean, std = x[:NF].mean(0, keepdims=True), x[:NF].std(0, keepdims=True)
        std = np.where(std > 1e-6, std, 1.)
        yield name, ((x - mean) / std).astype(np.float32), mean, std


def fit_identities(out):
    frame = c.load(out / 'fixed/response64_frame.npz')
    response = c.load(out / 'fixed/response_targets.npz')
    target = ((response['rebuilt_fit'] - frame['mean']) @ frame['basis']) / frame['scale']
    y = t.tensor(target.astype(np.float64)); ym = y.mean(0, keepdim=True)
    # FP32 kernels, FP64 Cholesky and fitted weights. Save exact transforms for
    # fresh-process replay; unlike previous probe, support is not truncated.
    kernel = torch.zeros((2057, NF), device='cuda', dtype=torch.float64)
    for name, values, mean, std in normalized_blocks(out):
        x = t.tensor(values)
        kernel += (x @ x[:NF].T / x.shape[1]).double()
        del x
    for alpha in ALPHAS:
        mode = 'full_support_a' + str(int(alpha))
        folder = out / 'identities' / mode; folder.mkdir(parents=True)
        K = kernel[:NF] / alpha
        K = .5 * (K + K.T); K.diagonal().add_(1.)
        dual = torch.cholesky_solve(y - ym, torch.linalg.cholesky(K))
        pred = torch.zeros((2057, 64), device='cuda', dtype=torch.float64) + ym
        states = {'intercept': ym.cpu().numpy()}
        for name, values, mean, std in normalized_blocks(out):
            x = t.tensor(values).double()
            beta = x[:NF].T @ dual / (alpha * x.shape[1])
            pred += x @ beta
            states.update({name + '_mean': mean, name + '_std': std, name + '_beta': beta.cpu().numpy()})
            del x, beta
        predicted = pred.cpu().numpy()
        pm, ps = predicted[:NF].mean(0, keepdims=True), predicted[:NF].std(0, keepdims=True)
        ps = np.maximum(ps, 1e-6)
        identity = ((predicted - pm) / ps).astype(np.float32)
        states.update(output_mean=pm, output_std=ps)
        c.save(folder / 'ridge.npz', **states)
        axes = c.load(out / 'inputs/features.npz'); arrays = {}
        for sp, sl in d.SPLITS.items():
            arrays.update({'identity_' + sp: identity[sl], 'perts_' + sp: axes['names'][sl], 'hgnc_ids_' + sp: axes['hgnc_ids'][sl]})
        c.save(folder / 'identity.npz', **arrays)
        report = {'alpha': alpha, 'width': 64, 'FIT_only': True, 'ridge_sha256': c.base.sha(folder/'ridge.npz'),
            'identity_sha256': c.base.sha(folder/'identity.npz'), 'FIT_response64_rowcorr': float(c.panel.pearson_rows(predicted[:NF], target).mean()),
            'TUNE_response64_rowcorr': float(c.panel.pearson_rows(predicted[1427:1784], ((response['rebuilt_tune']-frame['mean'])@frame['basis'])/frame['scale']).mean())}
        c.write(folder / 'projection.json', report); print('COHERENT_RIDGE', mode, report, flush=True)
    del kernel; gc.collect(); torch.cuda.empty_cache()


def make_data(out, mode):
    folder = out / 'identities' / mode
    emb = c.load(folder / 'identity.npz'); response = c.load(out / 'fixed/response_targets.npz')
    identity = {sp: t.tensor(emb['identity_' + sp]) for sp in d.SPLITS}
    tfolder = out / 'teachers' / mode
    np.testing.assert_array_equal(c.load(tfolder/'query.npz')['query'], emb['identity_fit'])
    hashes = {k: c.base.sha(v) for k, v in {'biological_identity': folder/'identity.npz', 'ridge': folder/'ridge.npz',
        'teacher': tfolder/'teacher.pt', 'teacher_keys': tfolder/'keys.npz', 'teacher_query': tfolder/'query.npz',
        'source_registry': out/'source_registry.json', 'source_blocks': out/'inputs/source_blocks.npz'}.items()}
    hashes.update({p.name: c.base.sha(p) for p in (out/'fixed').glob('*.npz')})
    data = {'device': torch.device('cuda'), 'legacy': identity, 'student_features': identity, 'similarity': identity,
        'perts': {sp: emb['perts_' + sp] for sp in d.SPLITS},
        'keys': F.normalize(t.tensor(c.load(tfolder/'keys.npz')['keys']), dim=1), 'memory': t.tensor(response['rebuilt_fit']),
        'targets': {sp: t.tensor(response['rebuilt_'+sp]) for sp in ('fit', 'tune')}, 'teacher_tune': None,
        'decoder': c.load(out/'fixed/decoder.npz')['decoder'], 'shifts': c.load(out/'fixed/shifts.npz'), 'hashes': hashes}
    assert data['legacy'] is data['student_features'] is data['similarity']
    return data


def train_student(args, mode, seed, rows, truth):
    data = make_data(args.out, mode)
    model = old.initialize_student(seed, data)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.base.LR, weight_decay=c.base.WD, fused=True)
    rng = torch.Generator(device='cuda').manual_seed(seed+29); history = []
    s.SPECS[mode] = {}
    for epoch in range(1, 17):
        model.train(); order = torch.randperm(NF, generator=rng, device='cuda')
        for start in range(0, NF, c.base.BATCH):
            v = c.a.learning.terms(model, data, 'fit', {}, order[start:start+c.base.BATCH])
            assert torch.isfinite(v[0]); optimizer.zero_grad(set_to_none=True); v[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.base.GRAD_CLIP, error_if_nonfinite=True); optimizer.step()
        model.eval()
        with torch.no_grad():
            history.append({'epoch': epoch, **{sp: c.pop.numeric_terms(c.a.learning.terms(model, data, sp, {})) for sp in ('fit','tune')}})
        if epoch in (8, 16):
            name = f'{mode}_e{epoch}_s{seed}'
            row = s.record(args, model, data, mode, seed, truth, history, epoch=epoch, name=name)
            row.update(identity_mode=mode, consistent_identity_consumers=True, teacher_epochs=10,
                legacy_biological_embedding_consumed=False, PPI_append_consumed=False, fixed_control_branch=True,
                changed_components=['complete_source_support', 'shared_FIT_response_ridge64', 'teacher_conditioning_and_keys', 'student', 'similarity_identity'],
                teacher_checkpoint_sha256=data['hashes']['teacher'], teacher_keys_sha256=data['hashes']['teacher_keys'],
                selected_config={'alpha': c.panel.read_json(args.out/'identities'/mode/'projection.json')['alpha'], 'teacher_epochs':10, 'student_epoch':epoch})
            rows.append(row); c.write(args.out/'tune_records.json', rows)
    del model, data, optimizer; gc.collect(); torch.cuda.empty_cache()


def freeze(out, rows):
    selected = max(rows, key=lambda r:r['tune_PD'])
    c.write(out/'tune_freeze.json', {'selected': selected['arm'], 'selected_variant': selected['variant'],
        'TUNE': {r['arm']:r['tune_PD'] for r in rows}, 'selection_scope':'Clean consistent candidates only; no automatic production replacement.',
        'all_predictions_frozen':True, 'HOLD_truth_opened_for_new_arms':False,
        'prediction_hashes': {r['arm']:r['hold_prediction_sha256'] for r in rows}})


def train(args):
    d.b.guard(); fit_identities(args.out)
    rows=[]; truth={sp:c.load(R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')}
    for alpha in ALPHAS:
        mode='full_support_a'+str(int(alpha)); folder=args.out/'teachers'/mode; folder.mkdir(parents=True)
        link(args.out/'fixed/bags.npz', folder/'bags.npz')
        c.save(folder/'query.npz', query=c.load(args.out/'identities'/mode/'identity.npz')['identity_fit'])
        old_root=t.teacher.R
        try:
            t.teacher.R=args.out/'fixed'
            t.teacher.fit_teacher(folder, 'current', 10)
        finally:
            t.teacher.R=old_root
        train_student(args, mode, 123460, rows, truth)
    freeze(args.out, rows)


def evaluate(args):
    t.norm.evaluate(args)


def verify(args):
    d.b.guard()
    for r in c.panel.read_json(args.out/'sources/receipts.json'):
        assert c.base.sha(args.out/r['relative_path']) == r['sha256']
    protocol=c.panel.read_json(args.out/'protocol.json')
    for name, sha in protocol['fixed_artifact_hashes'].items():
        assert c.base.sha(args.out/'fixed'/name) == sha
    checked=set()
    for row in c.panel.read_json(args.out/'results.json'):
        mode=row['identity_mode']; folder=args.out/'identities'/mode
        if mode not in checked:
            rr=c.load(folder/'ridge.npz'); pred=torch.zeros((2057,64),device='cuda',dtype=torch.float64)+t.tensor(rr['intercept'])
            for name, values, mean, std in normalized_blocks(args.out):
                np.testing.assert_array_equal(mean, rr[name+'_mean']); np.testing.assert_array_equal(std, rr[name+'_std'])
                pred += t.tensor(values).double() @ t.tensor(rr[name+'_beta'])
            identity=((pred.cpu().numpy()-rr['output_mean'])/rr['output_std']).astype(np.float32)
            saved=c.load(folder/'identity.npz')
            for sp,sl in d.SPLITS.items():
                np.testing.assert_array_equal(identity[sl],saved['identity_'+sp])
            tfolder=args.out/'teachers'/mode; bags=c.load(args.out/'fixed/bags.npz')
            model=t.norm.teacher_model(210,64)
            model.load_state_dict(torch.load(tfolder/'teacher.pt',map_location='cuda',weights_only=False)['state_dict']); model.eval()
            q=t.tensor(saved['identity_fit'])
            with torch.no_grad():
                keys=torch.cat([model(q[j:j+256],t.tensor(bags['bags'][j:j+256]),t.tensor(bags['masks'][j:j+256]))[0] for j in range(0,NF,256)])
            np.testing.assert_array_equal(keys.cpu().numpy(),c.load(tfolder/'keys.npz')['keys'])
            del model,bags,keys; checked.add(mode)
        data=make_data(args.out,mode); model=old.initialize_student(row['seed'],data); arm=args.out/'arms'/row['arm']
        assert c.base.sha(arm/'model.pt') == row['checkpoint_sha256']
        model.load_state_dict(torch.load(arm/'model.pt',map_location='cuda',weights_only=False)['state_dict']); model.eval()
        actual,_=c.pop.predict(model,data)
        for sp in d.SPLITS:
            for key,value in c.load(arm/(sp+'.npz')).items():
                np.testing.assert_array_equal(value,actual[sp][key])
        del model,data;gc.collect();torch.cuda.empty_cache()
    c.write(args.out/'runner_verification.json', {'verified':True,'maximum_absolute_error':0.,
        'scope':'Fresh-process pinned complete source blocks -> fitted ridge -> common identity -> teacher keys -> student and all FIT/TUNE/HOLD saved predictions; raw input hashes rechecked.',
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})
    print('COHERENT_REPLAY_EXACT',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'))
    p.add_argument('--out',type=Path,required=True);args=p.parse_args();globals()[args.phase](args)

if __name__=='__main__':main()
