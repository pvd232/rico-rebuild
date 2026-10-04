"""Read-only diagnostic of frozen panel checkpoints, never optimizer updates."""
from __future__ import annotations
import argparse, ast, base64, gc, gzip, hashlib, json, os, platform, random, types
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def extract(path, definitions, assignments=(), namespace=None):
    scope = dict(globals()) if namespace is None else dict(namespace)
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in definitions
             or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in assignments for t in n.targets)]
    found = {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert found == set(definitions), (path, found, definitions)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return types.SimpleNamespace(**scope)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def gradient_stats(names, parameters, response, identity, predicate):
    ids = [i for i, n in enumerate(names) if predicate(n)]
    if not ids:
        return None
    rr = ii = ri = 0.0
    size = 0
    for j in ids:
        r, i = response[j], identity[j]
        size += parameters[j].numel()
        if r is not None:
            rr += float(torch.sum(r.detach().double() ** 2).cpu())
        if i is not None:
            ii += float(torch.sum(i.detach().double() ** 2).cpu())
        if r is not None and i is not None:
            ri += float(torch.sum(r.detach().double() * i.detach().double()).cpu())
    rn, inn = rr ** .5, ii ** .5
    return {'parameter_count': size, 'response_norm': rn, 'identity_norm': inn,
            'identity_to_response_norm': inn / rn if rn else None,
            'cosine': ri / (rn * inn) if rn and inn else None,
            'response_dot_total': rr + ri,
            'response_dot_total_fraction_vs_response_alone': (rr + ri) / rr if rr else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    frozen_code = args.run / 'code/direct_mil_unified_encoder_panel.py'
    base_path = Path('/home/machina/actions-runner/_work/rico-rebuild/rico-rebuild/src/rico/experiments/archive/direct_mil_1500_clean_recovery.py')
    assert sha(base_path) == '2f3008ae143323b004b9a47d9514a373dc14d004b17332557712fa43893d38f6'
    base = extract(base_path, ('seed_all', 'rowcorr_t'), ('EXP',))
    domain_path = args.run / 'code/direct_mil.py'
    assert sha(domain_path) == '4a8c139d668934e7f900dbfd4c6d4c2b57c1cbb39da115daa3c1b0020fe97799'
    domain = extract(domain_path, ('DirectMILStudent',), ('HIDDEN_DIM', 'LATENT_DIM'),
                     namespace={**globals(), 'functional': F})
    definitions = ('read_json', 'normalized_adjacency', 'incoming_softmax', 'RelationGATv2', 'UnifiedEncoder',
                   'UnifiedStudent', 'load_assets', 'initialize', 'representations', 'retrieval_logits')
    panel = extract(frozen_code, definitions, ('SPLITS', 'SEEDS', 'CHECKPOINT_EPOCHS', 'SOURCE', 'CACHE',
                    'CONTROL', 'AG_MODALITIES', 'AG_FULL_DIMENSIONS', 'AG_PCA_MODALITIES', 'ARM_ORDER'),
                    namespace={**globals(), 'base': base, 'DirectMILStudent': domain.DirectMILStudent})
    panel.base.seed_all(123460)
    device = torch.device('cuda')
    with np.load(panel.CACHE / 'features.npz', allow_pickle=False) as z:
        perts = {s: z['perts_' + s].astype(str) for s in panel.SPLITS}
        legacy = {s: torch.as_tensor(np.asarray(z['input_' + s], np.float32), device=device) for s in panel.SPLITS}
    with np.load(panel.SOURCE / 'stack/family64.npz', allow_pickle=False) as z:
        hgnc = {s: z['hgnc_ids_' + ('hold_proxy' if s == 'hold' else s)].astype(str) for s in panel.SPLITS}
    with np.load(panel.SOURCE / 'stack/response_target_bundle.npz', allow_pickle=False) as z:
        memory = torch.as_tensor(np.asarray(z['coefficient_targets_fit'], np.float32), device=device)
    frozen_normalizers = args.run / 'assets/normalizers.npz'
    assets = panel.load_assets(args.run / 'assets/assets.npz', args.run / 'assets/metadata.json', perts, hgnc,
                               device, args.out / 'reused_normalizers.npz', normalizer_input=frozen_normalizers)
    data = {'device': device, 'legacy': legacy, 'assets': assets, 'memory': memory,
            'keys': F.normalize(torch.as_tensor(np.load(panel.CACHE / 'teacher_keys.npy', allow_pickle=False), device=device), dim=1)}
    report = {'protocol': {'checkpoint_seed': 123460, 'batch': 'first 128 canonical FIT rows',
                          'response_loss': 'MSE + 0.2*(1-rowcorr)', 'identity_loss': '1-cos(query,teacherkey)',
                          'self_donation': 'excluded', 'donor_identity_gradients': True, 'optimizer_updates': 0,
                          'limitations': 'One deterministic batch and one seed per checkpoint. Gradient norms are local, parameterization dependent and do not establish causality.',
                          'trainer_sha256': sha(frozen_code), 'normalizers_sha256': sha(frozen_normalizers),
                          'base_sha256': sha(base_path), 'domain_sha256': sha(domain_path),
                          'execution': 'Unmodified AST-extracted definitions; unused imports omitted; model and gradient functions exact frozen source',
                          'script_sha256': sha(__file__), 'hostname': platform.node(), 'torch': torch.__version__},
              'normalized_feature_statistics': {}, 'checkpoints': []}
    # Aggregation in bounded row chunks avoids an additional full AG copy.
    for name, values in assets['features'].items():
        report['normalized_feature_statistics'][name] = {}
        for split in panel.SPLITS:
            rows = assets['indices'][split]
            rows = rows[assets['masks'][name][rows]]
            rms, gt10, gt100, count, max_abs = [], 0, 0, 0, 0.0
            for chunk in rows.split(128):
                x = values[chunk]
                rms.extend(x.square().mean(1).sqrt().cpu().tolist())
                gt10 += int((x.abs() > 10).sum().cpu())
                gt100 += int((x.abs() > 100).sum().cpu())
                count += x.numel()
                max_abs = max(max_abs, float(x.abs().max().cpu()))
            report['normalized_feature_statistics'][name][split] = {
                'observed_rows': len(rows), 'dimensions': values.shape[1],
                'rms_mean': float(np.mean(rms)), 'rms_median': float(np.median(rms)),
                'rms_p90': float(np.quantile(rms, .9)), 'rms_max': max(rms),
                'fraction_abs_gt10': gt10 / count, 'fraction_abs_gt100': gt100 / count, 'max_abs': max_abs}
    idx = torch.arange(128, device=device)
    report['protocol']['fit_batch_perts'] = perts['fit'][:128].tolist()
    checkpoints = [('aligned_legacy', 16), ('raw_prior_mlp', 8), ('raw_prior_mlp', 32),
                   ('genept_hetero', 32), ('ag_mlp', 8), ('ag_mlp', 32), ('ag_ppi', 16)]
    for arm, epoch in checkpoints:
        checkpoint_path = args.run / 'runs' / arm / '123460' / str(epoch) / 'model.pt'
        model = panel.initialize(arm, 123460, data)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        model.train()
        query, z, z_fit = panel.representations(model, arm, data, 'fit', idx)
        with np.load(checkpoint_path.parent / 'fit_identity.npz', allow_pickle=False) as saved:
            replay = {'query': float(np.max(np.abs(query.detach().cpu().numpy() - saved['student_query'][:128]))),
                      'identity_z': float(np.max(np.abs(z.detach().cpu().numpy() - saved['identity_z'][:128])))}
        if max(replay.values()) > 1e-5:
            raise RuntimeError(('Saved representation replay failed', arm, epoch, replay))
        logits = panel.retrieval_logits(query, z, z_fit, data['keys'], self_idx=idx)
        weights = F.softmax(logits, 1)
        prediction = weights @ memory
        mse = F.mse_loss(prediction, memory[idx])
        corr = 1 - panel.base.rowcorr_t(prediction, memory[idx]).mean()
        identity = 1 - F.cosine_similarity(query, data['keys'][idx], dim=1).mean()
        response_loss = mse + .2 * corr
        named = list(model.named_parameters())
        names, parameters = [n for n, _ in named], [p for _, p in named]
        response_grads = torch.autograd.grad(response_loss, parameters, retain_graph=True, allow_unused=True)
        identity_grads = torch.autograd.grad(identity, parameters, allow_unused=True)
        predicates = {'all': lambda n: True, 'encoder': lambda n: n.startswith('encoder.'),
                      'student': lambda n: n.startswith('student.') if arm != 'aligned_legacy' else True}
        predicates.update({n: (lambda m, chosen=n: m == chosen) for n in names
                           if n.startswith('encoder.blocks.') and n.endswith('.0.weight')})
        groups = {key: gradient_stats(names, parameters, response_grads, identity_grads, predicate)
                  for key, predicate in predicates.items()}
        row = {'arm': arm, 'epoch': epoch, 'checkpoint_sha256': sha(checkpoint_path), 'saved_representation_replay_max_abs_error': replay,
               'losses': {'mse': float(mse), 'corr_loss': float(corr), 'response': float(response_loss), 'identity': float(identity)},
               'retrieval': {'mean_entropy': float((-(weights * weights.clamp_min(1e-30).log()).sum(1)).mean()),
                             'mean_max_weight': float(weights.max(1).values.mean()),
                             'self_weight_max': float(weights[torch.arange(128, device=device), idx].max())},
               'gradient_groups': groups}
        report['checkpoints'].append(row)
        print('GRADIENT_CHECKPOINT', json.dumps({'arm': arm, 'epoch': epoch, 'losses': row['losses'],
                                                'all': groups['all'], 'encoder': groups['encoder'], 'student': groups['student']}), flush=True)
        del model, checkpoint, query, z, z_fit, logits, weights, prediction, mse, corr, identity, response_loss
        del named, names, parameters, response_grads, identity_grads
        gc.collect()
        torch.cuda.empty_cache()
    target = args.out / 'unified_loss_gradient_diagnostic.json'
    target.write_text(json.dumps(report, indent=2) + '\n')
    payload = base64.b64encode(gzip.compress(target.read_bytes())).decode()
    print('GRADIENT_DIAGNOSTIC_B64', payload, flush=True)


if __name__ == '__main__':
    main()
