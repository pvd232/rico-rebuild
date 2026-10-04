"""Regularized clean identities after the direct neural objective overfit.

Four fixed probes: linear source fusion +/- typed graph profiles, and response-
neighbor neural fusion +/- the author graph. All finish with the same frozen
response64 target frame and a FIT-only ridge projection used by every MIL head.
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

from rico.experiments.archive import direct_mil_identity_train as t

c, d, R, bio, s = t.c, t.d, t.R, t.bio, t.s
MODES = ('linear_nongraph', 'linear_graph', 'neighbor_nongraph', 'neighbor_graph')
PARENT = t.a.EXP / 'direct_mil_identity/36354635190-1'


def initialize_student(seed, data):
    model = c.a.learning.gap.pinned.initialize('baseline', seed, data['device'])
    # Keep every other current student parameter and give the clean64 input a
    # deterministic, correctly scaled layer. No dummy176-D padding or PPI tail.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed + 101)
        model.body[0] = nn.Linear(64, model.body[0].out_features).to('cuda')
    return model


def train_student(data, seed):
    model = initialize_student(seed, data)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.base.LR, weight_decay=c.base.WD, fused=True)
    rng = torch.Generator(device='cuda').manual_seed(seed + 29)
    history = []
    for epoch in range(1, 17):
        model.train()
        order = torch.randperm(len(data['memory']), generator=rng, device='cuda')
        for start in range(0, len(order), c.base.BATCH):
            values = c.a.learning.terms(model, data, 'fit', {}, order[start:start+c.base.BATCH])
            assert torch.isfinite(values[0])
            optimizer.zero_grad(set_to_none=True); values[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.base.GRAD_CLIP, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            history.append({'epoch': epoch, **{sp: c.pop.numeric_terms(c.a.learning.terms(model, data, sp, {})) for sp in ('fit', 'tune')}})
    return model, history


def raw_blocks(out, graph):
    features, _, relations, _ = t.inputs(out)
    blocks = [features[k].cpu().numpy() for k in bio.MODALITIES]
    names = list(bio.MODALITIES)
    if graph:
        matrices = []
        for name, edge in relations.items():
            edge = edge.cpu().numpy(); matrix = np.zeros((2057, 2057), np.float32)
            matrix[edge[0], edge[1]] = 1.
            if name.startswith('grn_'):
                # Direction is represented within this relation, not counted
                # as an independent prior; exact symmetric copies are avoided.
                matrices.extend((matrix, matrix.T))
            else:
                matrices.append(np.maximum(matrix, matrix.T))
        blocks.append(d.m.l2(np.concatenate(matrices, 1)))
        names.append('typed_graph_neighbor_profiles')
    return blocks, names


def fit_projection(out, mode, blocks, names):
    folder = out / 'identities' / mode; folder.mkdir(parents=True, exist_ok=True)
    # These arrays define the frozen response target frame only. Do not load
    # the old biological Family64 vectors from this shared archive.
    with np.load(R / 'family.npz', allow_pickle=False) as f:
        basis = f['rebuilt_target_basis']; mean_y = f['rebuilt_target_mean']; scale_y = f['rebuilt_target_scale']
    response = c.load(R / 'response_targets.npz')
    targets = ((response['rebuilt_fit'] - mean_y) @ basis) / scale_y
    raw = np.concatenate(blocks, 1).astype(np.float64)
    mean, std = raw[:1427].mean(0, keepdims=True), raw[:1427].std(0, keepdims=True)
    std = np.where(std > 1e-6, std, 1.)
    standardized = (raw - mean) / std
    # Each block contributes its mean feature kernel; broad vocabularies do
    # not get extra weight merely because they have more columns.
    penalty = np.concatenate([np.full(block.shape[1], 20. * block.shape[1]) for block in blocks])
    x = torch.as_tensor(standardized, dtype=torch.float64, device='cuda')
    p = torch.as_tensor(penalty, device='cuda')
    y = torch.as_tensor(targets, dtype=torch.float64, device='cuda')
    ym = y.mean(0, keepdim=True)
    kernel = (x[:1427] / p) @ x[:1427].T
    kernel = .5 * (kernel + kernel.T)
    kernel.diagonal().add_(1.)
    beta = (x[:1427].T @ torch.cholesky_solve(y - ym, torch.linalg.cholesky(kernel))) / p[:, None]
    predicted = (x @ beta + ym).cpu().numpy()
    om, oscale = predicted[:1427].mean(0, keepdims=True), predicted[:1427].std(0, keepdims=True)
    oscale = np.maximum(oscale, 1e-6)
    identity = ((predicted - om) / oscale).astype(np.float32)
    axes = c.load(out / 'inputs/features.npz'); arrays = {}
    for sp, sl in d.SPLITS.items():
        arrays.update({'identity_' + sp: identity[sl], 'perts_' + sp: axes['names'][sl], 'hgnc_ids_' + sp: axes['hgnc_ids'][sl]})
    c.save(folder / 'identity.npz', **arrays)
    c.save(folder / 'ridge.npz', mean=mean, std=std, beta=beta.cpu().numpy(), intercept=ym.cpu().numpy(),
        output_mean=om, output_std=oscale, target_basis=basis, target_mean=mean_y, target_scale=scale_y, penalty=penalty)
    c.save(folder / 'source_blocks.npz', **dict(zip(names, blocks)))
    c.write(folder / 'projection.json', {'block_names': names, 'block_widths': [b.shape[1] for b in blocks],
        'penalty': '20 times block width per coordinate; fixed, not swept', 'identity_width': 64,
        'frozen_response_frame_source': str(R / 'family.npz'), 'response_frame_source_sha256': c.base.sha(R / 'family.npz'),
        'old_biological_Family64_loaded': False, 'FIT_only': True,
        'FIT_response64_prediction_correlation': float(c.panel.pearson_rows(predicted[:1427], targets).mean()),
        'TUNE_response64_prediction_correlation': float(c.panel.pearson_rows(predicted[1427:1784], ((response['rebuilt_tune'] - mean_y) @ basis) / scale_y).mean())})


def neighbor_encoder(args, mode):
    graph_mode = 'graph' if mode == 'neighbor_graph' else 'nongraph'
    feature, masks, relations, _ = t.inputs(args.out)
    fit_truth = F.normalize(t.tensor(c.load(R / 'labels/fit.npz')['gene_delta']), dim=1)
    similarity = fit_truth @ fit_truth.T; similarity.fill_diagonal_(-1e9)
    values, ids = similarity.topk(96, 1)
    target = torch.zeros_like(similarity).scatter_(1, ids, torch.softmax(values / .2, 1))
    eye = torch.eye(1427, dtype=torch.bool, device='cuda')
    c.base.seed_all(51); dims = {k: v.shape[1] for k, v in feature.items()}
    model = bio.BiologicalIdentity(dims, relations, graph_mode, args.out / 'code/txpert_exphormer.py').cuda()
    model.reconstruction.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0008, weight_decay=.0001)
    history = []; start = time.time()
    for epoch in range(1, 181):
        model.train(); optimizer.zero_grad(set_to_none=True)
        embedding, _ = model(feature, masks)
        unit = F.normalize(embedding[:1427], dim=1)
        logits = (unit @ unit.T / .1).masked_fill(eye, -1e9)
        neighbor = -(target * torch.log_softmax(logits, 1)).sum(1).mean()
        cov = unit.T @ unit / 1427
        decor = (cov - torch.diag(torch.diag(cov))).square().mean()
        loss = neighbor + .01 * decor
        assert torch.isfinite(loss)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True); optimizer.step()
        if epoch == 1 or epoch % 30 == 0:
            row = {'epoch': epoch, 'FIT_neighbor_loss': float(neighbor.detach()), 'FIT_covariance_penalty': float(decor.detach()), 'seconds': time.time() - start}
            history.append(row); print('REGULARIZED_NEIGHBOR_ENCODER', mode, row, flush=True)
    model.eval()
    with torch.no_grad():
        embedding = model(feature, masks)[0].cpu().numpy()
    folder = args.out / 'identities' / mode; folder.mkdir(parents=True)
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'dims': dims, 'mode': graph_mode, 'seed': 51, 'epoch': 180}, folder / 'encoder.pt')
    c.write(folder / 'history.json', history)
    del model, optimizer, feature, masks, relations; gc.collect(); torch.cuda.empty_cache()
    return [embedding], ['learned_neighbor_identity']


def prepare(args):
    d.b.guard(); args.out.mkdir(parents=True, exist_ok=False)
    assert c.panel.read_json(PARENT / 'runner_verification.json')['maximum_absolute_error'] == 0.
    a = c.panel.read_json(PARENT / 'cloud_results.ref.json'); assert a['all_cloud_files_verified']
    shutil.copytree(PARENT / 'inputs', args.out / 'inputs')
    shutil.copytree(PARENT / 'code', args.out / 'code')
    shutil.copyfile(PARENT / 'operator_checks.json', args.out / 'operator_checks.json')
    c.write(args.out / 'protocol.json', {'source_commit': os.environ['GITHUB_SHA'], 'github_run_id': os.environ['GITHUB_RUN_ID'],
        'parent_viper': a['snapshot'], 'modes': MODES, 'source_contract_unchanged': True,
        'reason': 'Direct neural coefficient objective overfit and compressed identity stable rank to5..6; retain clean sources and probe regularization.',
        'linear_graph_definition': 'Regularized learned fusion of typed neighbor profiles with non-graph attributes; this is not a TxPert GNN result.',
        'neighbor_graph_definition': 'Same pinned author ExphormerMG operators, now180 FIT response-neighbor updates followed by ridge response projection.',
        'projection': 'FIT-only block-width-normalized ridge into frozen whitened response64 frame; no old biological embeddings',
        'common_identity': 'Identical64-D vectors for teacher conditioning, student input and biological similarity',
        'student': '64->256->256->128; clean deterministic first-layer initialization, all other original parameters retained',
        'teacher': 'Current raw210 bags and original64-D teacher architecture/init; FIT10epochs',
        'fixed': 'Response basis, donors, targets, cluster controls, ctrl19/control20, gene shift and scoring/loss budgets',
        'FIT_used_for_fitting': True, 'TUNE_used_for_selection_only': True, 'FIT_plus_TUNE_refit': False,
        'HOLD_response_truth_access_before_prediction_freeze': False})


def train(args):
    d.b.guard(); rows = []
    truth = {sp: c.load(R / 'labels' / (sp + '.npz'))['gene_delta'] for sp in ('fit', 'tune')}
    for mode in MODES:
        if mode.startswith('neighbor_'):
            blocks, names = neighbor_encoder(args, mode)
        else:
            blocks, names = raw_blocks(args.out, mode == 'linear_graph')
        fit_projection(args.out, mode, blocks, names)
        folder = args.out / 'identities' / mode
        if mode.startswith('linear_'):
            torch.save({'kind': 'linear_source_fusion', 'ridge_sha256': c.base.sha(folder / 'ridge.npz'), 'mode': mode}, folder / 'encoder.pt')
        identity = c.load(folder / 'identity.npz')
        tfolder = args.out / 'teachers' / mode; tfolder.mkdir(parents=True)
        os.link(d.TEACHER / 'bags.npz', tfolder / 'bags.npz')
        c.save(tfolder / 'query.npz', query=identity['identity_fit'])
        t.teacher.fit_teacher(tfolder, 'current', 10)
        data = t.make_data(args.out, mode)
        model, history = train_student(data, 123460)
        s.SPECS[mode] = {}
        row = s.record(args, model, data, mode, 123460, truth, history)
        row.update(changed_components=['source_owned_identity.' + mode, 'common_response64_projection', 'teacher.conditioning_and_keys', 'student.input64', 'similarity.identity64'],
            teacher_checkpoint_sha256=data['hashes']['teacher'], teacher_keys_sha256=data['hashes']['teacher_keys'],
            identity_sha256=data['hashes']['biological_identity'], consistent_identity_consumers=True,
            legacy_biological_Family64_consumed=False, fixed_control_branch=True)
        rows.append(row); c.write(args.out / 'tune_records.json', rows)
        del model, data, blocks; gc.collect(); torch.cuda.empty_cache()
    c.write(args.out / 'tune_freeze.json', {'selected': max(rows, key=lambda r: r['tune_PD'])['variant'],
        'scope': 'Ranking clean diagnostic arms, not automatic production promotion',
        'TUNE': {r['variant']: r['tune_PD'] for r in rows}, 'HOLD_truth_opened_for_new_arms': False,
        'prediction_hashes': {r['arm']: r['hold_prediction_sha256'] for r in rows}})


def verify(args):
    d.b.guard()
    for row in c.panel.read_json(args.out / 'results.json'):
        mode = row['variant']; folder = args.out / 'identities' / mode
        if mode.startswith('linear_'):
            blocks, names = raw_blocks(args.out, mode == 'linear_graph')
        else:
            feature, masks, relations, _ = t.inputs(args.out)
            ck = torch.load(folder / 'encoder.pt', map_location='cuda', weights_only=False)
            c.base.seed_all(51)
            model = bio.BiologicalIdentity(ck['dims'], relations, ck['mode'], args.out / 'code/txpert_exphormer.py').cuda()
            model.load_state_dict(ck['state_dict']); model.eval()
            with torch.no_grad():
                value = model(feature, masks)[0].cpu().numpy()
            blocks, names = [value], ['learned_neighbor_identity']
            del model, feature, masks, relations
        originals = c.load(folder / 'source_blocks.npz')
        for name, value in zip(names, blocks):
            np.testing.assert_array_equal(value, originals[name])
        rr = c.load(folder / 'ridge.npz'); raw = np.concatenate(blocks, 1).astype(np.float64)
        pred = (t.tensor((raw - rr['mean']) / rr['std']) @ t.tensor(rr['beta']) + t.tensor(rr['intercept'])).cpu().numpy()
        identity = ((pred - rr['output_mean']) / rr['output_std']).astype(np.float32)
        saved = c.load(folder / 'identity.npz')
        for sp, sl in d.SPLITS.items():
            np.testing.assert_array_equal(identity[sl], saved['identity_' + sp])
        tfolder = args.out / 'teachers' / mode
        tm = t.norm.teacher_model(210, 64)
        tm.load_state_dict(torch.load(tfolder / 'teacher.pt', map_location='cuda', weights_only=False)['state_dict']); tm.eval()
        bags = c.load(tfolder / 'bags.npz'); q = t.tensor(saved['identity_fit'])
        with torch.no_grad():
            keys = torch.cat([tm(q[i:i+256], t.tensor(bags['bags'][i:i+256]), t.tensor(bags['masks'][i:i+256]))[0] for i in range(0, len(q), 256)])
        np.testing.assert_array_equal(keys.cpu().numpy(), c.load(tfolder / 'keys.npz')['keys'])
        data = t.make_data(args.out, mode); model = initialize_student(row['seed'], data)
        arm = args.out / 'arms' / row['arm']
        model.load_state_dict(torch.load(arm / 'model.pt', map_location='cuda', weights_only=False)['state_dict']); model.eval()
        actual, _ = c.pop.predict(model, data)
        for sp in d.SPLITS:
            for key, value in c.load(arm / (sp + '.npz')).items():
                np.testing.assert_array_equal(actual[sp][key], value)
        del model, tm, data, blocks, originals; gc.collect(); torch.cuda.empty_cache()
    c.write(args.out / 'runner_verification.json', {'verified': True, 'maximum_absolute_error': 0.,
        'scope': 'Fresh-process feature/graph source -> encoder/ridge -> common identity -> teacher -> student replay',
        'source_commit': os.environ['GITHUB_SHA'], 'github_run_id': os.environ['GITHUB_RUN_ID']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'train', 'evaluate', 'verify'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.phase == 'evaluate':
        t.norm.evaluate(args)
    else:
        globals()[args.phase](args)


if __name__ == '__main__':
    main()
