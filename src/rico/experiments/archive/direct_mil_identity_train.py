"""Bounded non-graph versus full typed-graph identity, FIT-only throughout.

One frozen 176-D identity supplies student inputs, teacher conditioning and
biological similarity. No previous Family64/144 or PPI append is consumed.
Controls, response basis, donor values and decoder are fixed to the root.
"""
from __future__ import annotations

import argparse
import gc
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_identity_assets as a
from rico.experiments.archive import direct_mil_identity_model as bio
from rico.experiments.archive import direct_mil_teacher_contract_restoration as teacher
from rico.experiments.archive import direct_mil_teacher_normalization_probe as norm

c, R, d, s = a.c, a.R, a.d, a.d.s
SOURCE = a.EXP / 'direct_mil_identity/sources_v1'
SOURCE_REV = '53f6b760e3d12032aa5ea744699fe40944a0c11ef9e1a40a89d42ed74a039ccc'
FEATURES_SHA = 'ea61fcbde4716ca8629ac97566a86f9a2c41b12d4d65f4b00c0da6ba8c4a428b'
RELATIONS_SHA = '64bbd79e81d726757739eb07d214ff1eb13c158a9db487f9dc8675fb19a31ca0'
AUTHOR = Path('vendor/txpert/gspp/models/pert_models/exphormer.py')
MODES = ('nongraph', 'graph')
EPOCHS = 120


def tensor(value):
    return torch.as_tensor(value, device='cuda')


def inputs(out):
    z = c.load(out / 'inputs/features.npz')
    feature = {k: tensor(d.m.l2(z[k])) for k in bio.MODALITIES}
    masks = {k: tensor(z[k + '_mask']) for k in bio.MODALITIES}
    relations = {k: tensor(v) for k, v in c.load(out / 'inputs/relations.npz').items()}
    # Author ExphormerMG local GAT consumes its first relation: physical PPI.
    relations = {k: relations[k] for k in ('ppi', 'go', 'corum', 'complex_portal', 'grn_activation', 'grn_repression', 'grn_unsigned')}
    return feature, masks, relations, z


def teacher_model(cell_dim, query_dim, historical_init=False):
    assert cell_dim == 210 and query_dim == bio.WIDTH and not historical_init
    model = norm.teacher_model(cell_dim, query_dim)
    # Preserve every non-query teacher initialization. Give all new identity
    # coordinates a deterministic fan-in-scaled initialization, not 112 zeros.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(123471)
        model.identity_query[0] = nn.Linear(query_dim, model.identity_query[0].out_features).to('cuda')
    return model


def make_data(out, mode):
    folder = out / 'identities' / mode
    emb = c.load(folder / 'identity.npz')
    response = c.load(R / 'response_targets.npz')
    identity = {sp: tensor(emb['identity_' + sp]) for sp in d.SPLITS}
    tfolder = out / 'teachers' / mode
    data = {'device': torch.device('cuda'), 'legacy': identity, 'student_features': identity,
        'similarity': identity, 'perts': {sp: emb['perts_' + sp] for sp in d.SPLITS},
        'keys': F.normalize(tensor(c.load(tfolder / 'keys.npz')['keys']), dim=1),
        'memory': tensor(response['rebuilt_fit']),
        'targets': {sp: tensor(response['rebuilt_' + sp]) for sp in ('fit', 'tune')},
        'teacher_tune': None, 'decoder': c.load(R / 'models/decoder.npz')['decoder'],
        'shifts': c.load(R / 'models/shifts.npz'),
        'hashes': {'biological_identity': c.base.sha(folder / 'identity.npz'),
            'biological_encoder': c.base.sha(folder / 'encoder.pt'),
            'teacher': c.base.sha(tfolder / 'teacher.pt'), 'teacher_keys': c.base.sha(tfolder / 'keys.npz'),
            'teacher_bags': c.base.sha(tfolder / 'bags.npz'),
            'response_targets': c.base.sha(R / 'response_targets.npz'),
            'decoder': c.base.sha(R / 'models/decoder.npz'), 'shifts': c.base.sha(R / 'models/shifts.npz'),
            'features': FEATURES_SHA, 'relations': RELATIONS_SHA}}
    assert data['legacy'] is data['student_features'] is data['similarity']
    query = c.load(tfolder / 'query.npz')['query']
    np.testing.assert_array_equal(query, emb['identity_fit'])
    return data


def prepare(args):
    d.b.guard()
    args.out.mkdir(parents=True, exist_ok=False)
    a.baseline(args.out)
    cloud = c.panel.read_json(SOURCE / 'cloud_results.ref.json')
    assert cloud['all_cloud_files_verified'] and cloud['snapshot']['revision'] == SOURCE_REV
    assert c.base.sha(SOURCE / 'features.npz') == FEATURES_SHA
    assert c.base.sha(SOURCE / 'relations.npz') == RELATIONS_SHA
    axes = c.load(SOURCE / 'features.npz')
    old_axes = c.load(R / 'descriptor.npz')
    np.testing.assert_array_equal(axes['names'], np.concatenate([old_axes['perts_' + sp] for sp in d.SPLITS]))
    target = args.out / 'inputs'; target.mkdir()
    for name in ('features.npz', 'relations.npz', 'vocabulary.npz', 'source_registry.json', 'source_receipts.json', 'sequence_mapping.json'):
        shutil.copyfile(SOURCE / name, target / name)
    code = args.out / 'code'; code.mkdir()
    shutil.copyfile(AUTHOR, code / 'txpert_exphormer.py')
    shutil.copyfile('vendor/txpert/license.pdf', code / 'txpert_license.pdf')
    shutil.copyfile('vendor/txpert/configs/config-exphormer-mg.yaml', code / 'txpert_config.yaml')
    checks = bio.parity_checks(AUTHOR)
    c.write(args.out / 'operator_checks.json', checks)
    c.write(args.out / 'protocol.json', {'source_commit': os.environ['GITHUB_SHA'],
        'github_run_id': os.environ['GITHUB_RUN_ID'], 'source_viper': cloud['snapshot'],
        'modes': MODES, 'encoder_seed': 51, 'encoder_epochs': EPOCHS,
        'encoder_objective': {'coefficient_standardized_MSE': 1., 'coefficient_row_correlation': .2,
                              'self_excluded_retrieval_standardized_MSE': 1., 'retrieval_row_correlation': .2},
        'encoder_optimizer': {'name': 'AdamW', 'lr': .0008, 'weight_decay': .0001, 'full_batch_updates': EPOCHS},
        'teacher_epochs': 10, 'teacher_seed': 123460, 'teacher_new_query_layer_seed': 123471,
        'student_epochs': 16, 'student_seed': 123460, 'identity_width': bio.WIDTH,
        'MIL_scorer': {'temperature': .2, 'biological_weight': 4., 'donors': 1427, 'FIT_self_excluded': True},
        'fixed': ['control cluster predictor', 'ctrl19/control20', 'response basis', 'FIT donor values', 'decoder', 'gene shift'],
        'retrained': ['shared biological encoder', 'teacher conditioning and FIT keys', 'student'],
        'consistency': 'Exactly the same saved identity176 used by student, teacher query, and separate biological similarity',
        'schedule': 'FIT reconstruction + retrieval encoder -> freeze -> FIT teacher10 -> freeze -> student16',
        'graph_runtime': 'Author ExphormerMG class bodies; native torch additive-scatter adapter; PyG GATv2',
        'graph_adaptations': ['Shared non-graph feature trunk replaces author learned node-ID table',
            'RICO physical/GO/CORUM/ComplexPortal/curated GRN sources replace original STRING/GO',
            'FIT-only batch normalization, external graph topology on all2057 nodes',
            'Author local physical GAT, four128-D layers, two heads, dropout.1, self/reverse/expander3 retained',
            'Output176 identity and RICO reconstruction/retrieval losses replace author full cell predictor'],
        'source_ingestion': 'Each modality ingested once; the graph transforms the shared node trunk. No extra cached feature copies.',
        'new_source_information_in_graph_arm': 'Graph-only sources are absent from nongraph; contrast is whole graph contribution, not isolated message passing',
        'selection': 'Fixed matched training budget. Report both HOLD scores. Architectural coherence and repeatability matter; tiny TUNE differences are not a rejection gate.',
        'FIT_used_for_fitting': True, 'TUNE_used_for_selection_only': True, 'FIT_plus_TUNE_refit': False,
        'HOLD_response_truth_access_before_prediction_freeze': False})
    print('IDENTITY_PORT_CHECKS', checks, flush=True)


def encoder_terms(embedding, head, memory, targets, mean, std, fit=True):
    nf = len(memory)
    fit_embedding = F.normalize(embedding[:nf], dim=1)
    query = embedding[:nf] if fit else embedding[nf:nf + len(targets)]
    pz = head[:nf] if fit else head[nf:nf + len(targets)]
    logits = F.normalize(query, dim=1) @ fit_embedding.T / .1
    if fit:
        logits = logits.masked_fill(torch.eye(nf, device='cuda', dtype=torch.bool), -torch.inf)
    prediction = torch.softmax(logits, 1) @ memory
    direct = pz * std + mean
    mse = F.mse_loss(pz, (targets - mean) / std)
    corr = 1 - c.base.rowcorr_t(direct, targets).mean()
    rmse = F.mse_loss((prediction - mean) / std, (targets - mean) / std)
    rcorr = 1 - c.base.rowcorr_t(prediction, targets).mean()
    loss = mse + .2 * corr + rmse + .2 * rcorr
    return loss, (mse, corr, rmse, rcorr), prediction


def train_encoder(args, mode):
    folder = args.out / 'identities' / mode; folder.mkdir(parents=True)
    feature, masks, relations, source = inputs(args.out)
    response = c.load(R / 'response_targets.npz')
    targets = {sp: tensor(response['rebuilt_' + sp]) for sp in ('fit', 'tune')}
    memory = targets['fit']; mean = memory.mean(0, keepdim=True); std = memory.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    c.base.seed_all(51)
    dims = {k: v.shape[1] for k, v in feature.items()}
    model = bio.BiologicalIdentity(dims, relations, mode, args.out / 'code/txpert_exphormer.py').cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.0001)
    history = []; start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        embedding, head = model(feature, masks)
        loss, terms, _ = encoder_terms(embedding, head, memory, memory, mean, std)
        assert torch.isfinite(loss), (mode, epoch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if epoch == 1 or epoch % 20 == 0:
            model.eval()
            with torch.no_grad():
                embedding, head = model(feature, masks)
                row = {'epoch': epoch, 'seconds': time.time() - start}
                for sp in ('fit', 'tune'):
                    _, values, pred = encoder_terms(embedding, head, memory, targets[sp], mean, std, sp == 'fit')
                    row[sp] = dict(zip(('head_MSE_standardized', 'head_correlation_loss', 'retrieval_MSE_standardized', 'retrieval_correlation_loss'), [float(v) for v in values]))
                    row[sp]['retrieval_coefficient_rowcorr'] = float(c.base.rowcorr_t(pred, targets[sp]).mean())
            history.append(row); print('IDENTITY_ENCODER', mode, row, flush=True)
    model.eval()
    with torch.no_grad():
        embedding, head = model(feature, masks)
        embedding, head = embedding.cpu().numpy(), head.cpu().numpy()
    arrays = {}
    for sp, sl in d.SPLITS.items():
        arrays.update({'identity_' + sp: embedding[sl], 'perts_' + sp: source['names'][sl], 'hgnc_ids_' + sp: source['hgnc_ids'][sl]})
    c.save(folder / 'identity.npz', **arrays)
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'dims': dims, 'mode': mode, 'epoch': EPOCHS, 'seed': 51}, folder / 'encoder.pt')
    c.write(folder / 'history.json', history)
    if mode == 'graph':
        c.save(folder / 'graph_structure.npz', edge_index=model.graph.edge_index.cpu().numpy(),
            edge_types=model.graph.edge_type_multihot.cpu().numpy(), local_edges=model.graph.local_edge_index.cpu().numpy())
    del model, optimizer, feature, masks, relations, memory, targets
    gc.collect(); torch.cuda.empty_cache()


def train(args):
    d.b.guard(); rows = []
    truth = {sp: c.load(R / 'labels' / (sp + '.npz'))['gene_delta'] for sp in ('fit', 'tune')}
    for mode in MODES:
        train_encoder(args, mode)
        identity = c.load(args.out / 'identities' / mode / 'identity.npz')
        tfolder = args.out / 'teachers' / mode; tfolder.mkdir(parents=True)
        root_pin = c.panel.read_json(a.PIN)
        assert c.base.sha(d.TEACHER / 'bags.npz') == root_pin['teacher']['bags_sha256']
        os.link(d.TEACHER / 'bags.npz', tfolder / 'bags.npz')
        c.save(tfolder / 'query.npz', query=identity['identity_fit'])
        original_factory = teacher.make_teacher
        try:
            teacher.make_teacher = teacher_model
            teacher.fit_teacher(tfolder, 'current', 10)
        finally:
            teacher.make_teacher = original_factory
        data = make_data(args.out, mode)
        s.SPECS[mode] = {}
        student, history = s.train(data, mode, 123460)
        row = s.record(args, student, data, mode, 123460, truth, history)
        row.update(changed_components=['one_biological_identity.' + mode, 'teacher.conditioning_and_keys', 'student.input', 'similarity.input'],
            encoder_epoch=EPOCHS, teacher_epoch=10, identity_sha256=data['hashes']['biological_identity'],
            teacher_checkpoint_sha256=data['hashes']['teacher'], teacher_keys_sha256=data['hashes']['teacher_keys'],
            consistent_identity_consumers=True, legacy_Family64_consumed=False,
            fixed_control_branch=True, scope='whole consistent identity migration; graph contrast includes graph-only source information')
        rows.append(row); c.write(args.out / 'tune_records.json', rows)
        del data, student; gc.collect(); torch.cuda.empty_cache()
    c.write(args.out / 'tune_freeze.json', {'selected': max(rows, key=lambda r: r['tune_PD'])['variant'],
        'selection_scope': 'ranking among the two clean arms; deployment promotion deferred pending complete results',
        'TUNE': {r['variant']: r['tune_PD'] for r in rows}, 'HOLD_truth_opened_for_new_arms': False,
        'prediction_hashes': {r['arm']: r['hold_prediction_sha256'] for r in rows}})


def verify(args):
    d.b.guard()
    feature, masks, relations, _ = inputs(args.out)
    for row in c.panel.read_json(args.out / 'results.json'):
        mode = row['variant']; folder = args.out / 'identities' / mode
        ck = torch.load(folder / 'encoder.pt', map_location='cuda', weights_only=False)
        c.base.seed_all(51)
        model = bio.BiologicalIdentity(ck['dims'], relations, mode, args.out / 'code/txpert_exphormer.py').cuda()
        model.load_state_dict(ck['state_dict']); model.eval()
        with torch.no_grad():
            embedding, _ = model(feature, masks)
        saved = c.load(folder / 'identity.npz')
        for sp, sl in d.SPLITS.items():
            np.testing.assert_array_equal(embedding[sl].cpu().numpy(), saved['identity_' + sp])
        tfolder = args.out / 'teachers' / mode
        bags = c.load(tfolder / 'bags.npz'); query = tensor(c.load(tfolder / 'query.npz')['query'])
        tm = teacher_model(210, bio.WIDTH)
        tm.load_state_dict(torch.load(tfolder / 'teacher.pt', map_location='cuda', weights_only=False)['state_dict']); tm.eval()
        with torch.no_grad():
            keys = torch.cat([tm(query[i:i+256], tensor(bags['bags'][i:i+256]), tensor(bags['masks'][i:i+256]))[0] for i in range(0, len(query), 256)])
        np.testing.assert_array_equal(keys.cpu().numpy(), c.load(tfolder / 'keys.npz')['keys'])
        data = make_data(args.out, mode); student = c.a.learning.initialize({'seed': 123460}, data)
        arm = args.out / 'arms' / row['arm']
        student.load_state_dict(torch.load(arm / 'model.pt', map_location='cuda', weights_only=False)['state_dict']); student.eval()
        predictions, _ = c.pop.predict(student, data)
        for sp in d.SPLITS:
            for key, value in c.load(arm / (sp + '.npz')).items():
                np.testing.assert_array_equal(predictions[sp][key], value)
        del model, tm, student, data; gc.collect(); torch.cuda.empty_cache()
    c.write(args.out / 'runner_verification.json', {'verified': True, 'maximum_absolute_error': 0.,
        'scope': 'Fresh-process source features -> encoder -> consistent identity -> teacher keys -> MIL FIT/TUNE/HOLD predictions',
        'source_commit': os.environ['GITHUB_SHA'], 'github_run_id': os.environ['GITHUB_RUN_ID']})
    print('IDENTITY_REPLAY_EXACT', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'train', 'evaluate', 'verify'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.phase == 'evaluate':
        norm.evaluate(args)
    else:
        globals()[args.phase](args)


if __name__ == '__main__':
    main()
