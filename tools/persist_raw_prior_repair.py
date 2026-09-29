"""Persist audited no-training intervention under an explicit manual audit ID."""
import hashlib, json, platform, shutil
from pathlib import Path
import numpy as np


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    root = Path('/home/machina/rico-controlstate-stopping-experiment')
    original = root / 'unified_encoder_panel/36160635802-1'
    out = root / 'unified_raw_prior_inference_repair/20260925'
    diagnostic = root / 'unified_loss_gradient_diagnostic/20260925'
    code = out / 'code'
    code.mkdir(exist_ok=True)
    for name in ('unified_raw_prior_inference_repair.py', 'unified_loss_gradient_diagnostic.py', 'unified_sparse_feature_audit.py', 'persist_raw_prior_repair.py'):
        shutil.copy2(root / name, code / name)
    shutil.copy2(original / 'code/targeted_l4_portability.py', code / 'targeted_l4_portability.py')
    shutil.copy2(original / 'cloud_results.ref.json', out / 'original_model_cloud.ref.json')
    for name in ('unified_loss_gradient_diagnostic.json', 'unified_sparse_feature_audit.json'):
        shutil.copy2(diagnostic / name, out / name)
    source_paths = [original / 'assets/assets.npz', original / 'assets/metadata.json', original / 'assets/normalizers.npz',
                    root / 'targeted_architecture_audit/36146908076-1/teacher_keys.npy',
                    root / 'direct_mil_1500_clean_recovery/stack/response_target_bundle.npz',
                    root / 'strict_fit_only_1500/global_control_scoring_truth.npz']
    provenance = {str(p): {'sha256': digest(p), 'bytes': p.stat().st_size} for p in source_paths}
    (out / 'original_inputs_hashes.json').write_text(json.dumps(provenance, indent=2) + '\n')
    masks = {}
    with np.load(original / 'assets/assets.npz', allow_pickle=False) as a:
        masks['genes'] = a['genes'].astype(str)
        masks['fit_indices'] = a['fit_indices']
        for name in ('raw_gene_family', 'raw_corum'):
            raw = a[name]
            unsupported = (raw[a['fit_indices']] == 0).all(0)
            masks[name + '_unsupported_fit_zero_columns'] = unsupported
            assert unsupported.sum() == {'raw_gene_family': 2051, 'raw_corum': 6}[name]
    np.savez_compressed(out / 'frozen_unsupported_column_mask.npz', **masks)
    result = json.loads((out / 'raw_prior_inference_repair.json').read_text())
    errors = {}
    for row in result['rows']:
        prefix = str(row['epoch']) + '/' + str(row['seed'])
        for k, v in row['fit_replay_max_abs_change'].items():
            errors[prefix + '/fit/' + k] = v
        for split, scores in row['scores'].items():
            errors[prefix + '/' + split + '/original_coefficients'] = scores['original_coefficient_replay_max_abs_error']
            errors[prefix + '/' + split + '/unaffected_mean_score_change'] = abs(scores['unaffected_mean_delta'])
    assert len(result['rows']) == 9
    assert max(errors.values()) == 0
    verification = {'verified': True, 'audit_id': 'raw_prior_support_repair_20260925',
                    'execution_kind': 'manual read-only checkpoint inference diagnostic via authorized SSH; not a new GitHub Actions training run',
                    'original_github_actions_run': 36160635802, 'host': platform.node(), 'no_optimizer_updates': True,
                    'checkpoint_count': len(result['rows']), 'max_replay_or_unaffected_score_error': max(errors.values()),
                    'absolute_errors': errors, 'limitations': result['protocol']['selection'],
                    'script_sha256': digest(Path(__file__))}
    (out / 'runner_verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print('REPAIR_AUDIT_VERIFIED', json.dumps({k: verification[k] for k in ('verified', 'audit_id', 'host', 'checkpoint_count', 'max_replay_or_unaffected_score_error')}), flush=True)


if __name__ == '__main__':
    main()
