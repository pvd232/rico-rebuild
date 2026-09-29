"""Zero unsupported sparse coordinates at inference; no fitting or updates."""
import argparse, base64, gc, gzip, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from unified_loss_gradient_diagnostic import extract, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = Path('/home/machina/actions-runner/_work/rico-rebuild/rico-rebuild/src/rico')
    base_path = source / 'experiments/direct_mil_1500_clean_recovery.py'
    assert sha(base_path) == '2f3008ae143323b004b9a47d9514a373dc14d004b17332557712fa43893d38f6'
    base = extract(base_path, ('seed_all',), ('EXP',))
    domain_path = args.run / 'code/direct_mil.py'
    assert sha(domain_path) == '4a8c139d668934e7f900dbfd4c6d4c2b57c1cbb39da115daa3c1b0020fe97799'
    import unified_loss_gradient_diagnostic as utility
    domain = extract(domain_path, ('DirectMILStudent',), ('HIDDEN_DIM', 'LATENT_DIM'),
                     namespace={**vars(utility), 'functional': F})
    metric_path = source / 'eval/metrics.py'
    assert sha(metric_path) == 'ee71f4815eb353af88e587faba6c5b1a1f801bbe1407eb3648ae61c02ed8cc01'
    metric = extract(metric_path, ('pearson_rows', 'pearson_delta'))
    frozen_code = args.run / 'code/direct_mil_unified_encoder_panel.py'
    definitions = ('read_json', 'normalized_adjacency', 'incoming_softmax', 'RelationGATv2', 'UnifiedEncoder',
                   'UnifiedStudent', 'load_assets', 'initialize', 'representations', 'retrieval_logits')
    panel = extract(frozen_code, definitions, ('SPLITS', 'SEEDS', 'CHECKPOINT_EPOCHS', 'SOURCE', 'CACHE',
                    'CONTROL', 'AG_MODALITIES', 'AG_FULL_DIMENSIONS', 'AG_PCA_MODALITIES', 'ARM_ORDER'),
                    namespace={**vars(utility), 'base': base, 'DirectMILStudent': domain.DirectMILStudent})
    base.seed_all(123460)
    device = torch.device('cuda')
    with np.load(panel.CACHE / 'features.npz', allow_pickle=False) as z:
        perts = {s: z['perts_' + s].astype(str) for s in panel.SPLITS}
    with np.load(panel.SOURCE / 'stack/family64.npz', allow_pickle=False) as z:
        hgnc = {s: z['hgnc_ids_' + ('hold_proxy' if s == 'hold' else s)].astype(str) for s in panel.SPLITS}
    with np.load(panel.SOURCE / 'stack/response_target_bundle.npz', allow_pickle=False) as z:
        memory = torch.as_tensor(np.asarray(z['coefficient_targets_fit'], np.float32), device=device)
        decoder = np.asarray(z['response_decoder'], np.float32)
    metadata = json.loads((args.run / 'assets/metadata.json').read_text())
    metadata['arms'] = {'raw_prior_mlp': metadata['arms']['raw_prior_mlp']}
    (args.out / 'raw_only_metadata.json').write_text(json.dumps(metadata))
    assets = panel.load_assets(args.run / 'assets/assets.npz', args.out / 'raw_only_metadata.json', perts, hgnc,
                              device, args.out / 'reused_normalizers.npz', normalizer_input=args.run / 'assets/normalizers.npz')
    data = {'device': device, 'assets': assets, 'memory': memory,
            'keys': F.normalize(torch.as_tensor(np.load(panel.CACHE / 'teacher_keys.npy', allow_pickle=False), device=device), dim=1)}
    original_features = dict(assets['features'])
    repaired_features = dict(original_features)
    changes = {}
    affected = {s: np.zeros(len(perts[s]), bool) for s in panel.SPLITS}
    for name in ('raw_gene_family', 'raw_corum'):
        values = original_features[name]
        fit_values = values[assets['indices']['fit']]
        unsupported = (fit_values == 0).all(0)
        repaired = values.clone()
        repaired[:, unsupported] = 0
        repaired_features[name] = repaired
        changes[name] = {'zero_fit_columns': int(unsupported.sum()), 'fit_feature_max_abs_change': float((repaired[assets['indices']['fit']] - fit_values).abs().max())}
        for s in panel.SPLITS:
            changed = (values[assets['indices'][s]][:, unsupported] != 0).any(1).cpu().numpy()
            changes[name][s + '_affected_rows'] = int(changed.sum())
            affected[s] |= changed
    truth = {}
    with np.load(base.EXP / 'strict_fit_only_1500/global_control_scoring_truth.npz', allow_pickle=False) as z:
        for s in ('tune', 'hold'):
            np.testing.assert_array_equal(z['perts_' + s].astype(str), perts[s])
            truth[s] = np.asarray(z['global_delta_' + s], np.float32)
    report = {'protocol': {'no_training': True, 'original_weights_unchanged': True, 'training_features_unchanged': True,
                          'intervention': 'Set only FIT-all-zero normalized gene_family/CORUM coordinates to zero in all splits',
                          'shift': 'Recover fixed control shift per original saved prediction as gene_delta - coefficients@decoder.T; no ridge refit',
                          'selection': 'Post-hoc bug diagnostic after HOLD exposed; cannot count as independent validation',
                          'script_sha256': sha(__file__), 'trainer_sha256': sha(frozen_code), 'normalizers_sha256': sha(args.run / 'assets/normalizers.npz')},
              'feature_changes': changes, 'rows': [], 'aggregates': {}}
    all_scores = {}
    with torch.no_grad():
        for epoch in (8, 16, 32):
            all_scores[epoch] = {s: {'original': [], 'repaired': []} for s in ('tune', 'hold')}
            for seed in panel.SEEDS:
                cp = args.run / 'runs/raw_prior_mlp' / str(seed) / str(epoch) / 'model.pt'
                model = panel.initialize('raw_prior_mlp', seed, data)
                model.load_state_dict(torch.load(cp, map_location=device, weights_only=False)['state_dict'], strict=True)
                model.eval()
                assets['features'] = original_features
                q0, z0, f0 = panel.representations(model, 'raw_prior_mlp', data, 'fit')
                fit_indices = torch.arange(len(memory), device=device)
                c0 = F.softmax(panel.retrieval_logits(q0, z0, f0, data['keys'], self_idx=fit_indices), 1) @ memory
                assets['features'] = repaired_features
                q1, z1, f1 = panel.representations(model, 'raw_prior_mlp', data, 'fit')
                c1 = F.softmax(panel.retrieval_logits(q1, z1, f1, data['keys'], self_idx=fit_indices), 1) @ memory
                parity = {'query': float((q0 - q1).abs().max()), 'identity_z': float((z0 - z1).abs().max()), 'coefficients_excluding_self': float((c0 - c1).abs().max())}
                assert max(parity.values()) == 0., parity
                row = {'seed': seed, 'epoch': epoch, 'checkpoint_sha256': sha(cp), 'fit_replay_max_abs_change': parity, 'scores': {}}
                for s in ('tune', 'hold'):
                    with np.load(cp.parent / (s + '.npz'), allow_pickle=False) as old:
                        old_coeff = old['coefficients'].copy()
                        old_delta = old['gene_delta'].copy()
                    assets['features'] = original_features
                    qo, zo, fo = panel.representations(model, 'raw_prior_mlp', data, s)
                    replay_coeff = (F.softmax(panel.retrieval_logits(qo, zo, fo, data['keys']), 1) @ memory).cpu().numpy()
                    original_replay_error = float(np.abs(replay_coeff - old_coeff).max())
                    assert original_replay_error < 1e-6, original_replay_error
                    assets['features'] = repaired_features
                    q, z, f = panel.representations(model, 'raw_prior_mlp', data, s)
                    coeff = (F.softmax(panel.retrieval_logits(q, z, f, data['keys']), 1) @ memory).cpu().numpy()
                    shift = old_delta.astype(np.float64) - (old_coeff @ decoder.T).astype(np.float64)
                    repaired_delta = np.asarray(coeff @ decoder.T + shift, np.float32)
                    old_scores = metric.pearson_rows(old_delta, truth[s])
                    new_scores = metric.pearson_rows(repaired_delta, truth[s])
                    all_scores[epoch][s]['original'].append(old_scores)
                    all_scores[epoch][s]['repaired'].append(new_scores)
                    row['scores'][s] = {'original': float(old_scores.mean()), 'repaired': float(new_scores.mean()), 'delta': float((new_scores - old_scores).mean()),
                                        'original_coefficient_replay_max_abs_error': original_replay_error,
                                        'affected_rows': int(affected[s].sum()), 'affected_mean_delta': float((new_scores - old_scores)[affected[s]].mean()),
                                        'unaffected_mean_delta': float((new_scores - old_scores)[~affected[s]].mean())}
                    folder = args.out / str(epoch) / str(seed)
                    folder.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(folder / (s + '.npz'), perts=perts[s], coefficients=coeff, gene_delta=repaired_delta,
                                        original_scores=old_scores, repaired_scores=new_scores, affected=affected[s])
                report['rows'].append(row)
                print('RAW_REPAIR_CHECKPOINT', json.dumps(row), flush=True)
                del model
                gc.collect()
    rng = np.random.default_rng(64209)
    for ep, split_scores in all_scores.items():
        report['aggregates'][str(ep)] = {}
        for s, scores in split_scores.items():
            a, b = np.stack(scores['original']), np.stack(scores['repaired'])
            d = b - a
            boot = []
            for _ in range(2000):
                seeds = rng.integers(0, len(d), size=len(d))
                rows = rng.integers(0, d.shape[1], size=d.shape[1])
                boot.append(float(d[seeds][:, rows].mean()))
            report['aggregates'][str(ep)][s] = {'original_mean': float(a.mean()), 'repaired_mean': float(b.mean()), 'paired_delta': float(d.mean()),
                'crossed_seed_perturbation_bootstrap_95pct': np.quantile(boot, [.025, .975]).tolist(),
                'paired_seed_wins': int((d.mean(1) > 0).sum()), 'repaired_seed_sd': float(b.mean(1).std(ddof=1))}
    report['descriptive_tune_selected_epoch'] = max(report['aggregates'], key=lambda e: report['aggregates'][e]['tune']['repaired_mean'])
    target = args.out / 'raw_prior_inference_repair.json'
    target.write_text(json.dumps(report, indent=2) + '\n')
    print('RAW_REPAIR_B64', base64.b64encode(gzip.compress(target.read_bytes())).decode(), flush=True)


if __name__ == '__main__':
    main()
