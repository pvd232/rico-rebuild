"""Bounded FIT-only restoration of the historical teacher input/training contract."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.config import ResponseBlockConfig
from rico.domain.archive import response_blocks as blocks
from rico.experiments.archive import direct_mil_teacher_normalization_probe as n
from rico.experiments.archive import direct_mil_modern_family_screen as s
from rico.experiments.archive.direct_mil_gap_teacher import Teacher as HistoricalTeacher

b, c, R = n.b, n.c, n.R
PARENT = R.parent.parent / 'direct_mil_crossfit/36338248321-1'
RAW = PARENT.parent / 'work_v1/raw'
PIN = 'configs/frozen_direct_mil_teacher_response210_candidate_2026-09-27.json'
SINGLE = {
    'control_tail64': ('response210', 'family_tail64', 'current', 10),
    'response40': ('response210', 'family_response40', 'current', 10),
    'cell_control20': ('response230', 'family64', 'current', 10),
    'raw_coefficient_bag': ('historical210', 'family64', 'current', 10),
    'historical_objective10': ('response210', 'family64', 'historical', 10),
    'current_objective48': ('response210', 'family64', 'current', 48),
}
JOINT = {
    'historical_objective48': ('response210', 'family64', 'historical', 48),
    'full_inputs_current10': ('historical230', 'core84_response40', 'current', 10),
    'full_contract48': ('historical230', 'core84_response40', 'historical', 48),
}

class HistoricalTeacherAdapter(HistoricalTeacher):
    """Keep the historical cell-first constructor and adapt argument order only."""
    def forward(self, query, bags, masks):
        return super().forward(bags, masks, query)

def make_teacher(cell_dim, query_dim, historical_init=False):
    if historical_init:
        c.base.seed_all(123460)
        return HistoricalTeacherAdapter(cell_dim, query_dim).to('cuda')
    return n.teacher_model(cell_dim, query_dim)

def tensor(x):
    return torch.as_tensor(x, device='cuda')

def standardized(x):
    values = x.astype(np.float64)
    mean = values.mean(0, keepdims=True)
    std = values.std(0, keepdims=True)
    std = np.where(std > 1e-6, std, 1.)
    return ((values - mean) / std).astype(np.float32), mean, std

def occupancy(coeff, mapper):
    signed = np.concatenate([np.maximum(coeff, 0), np.maximum(-coeff, 0)], axis=1).astype(np.float64)
    return (signed @ mapper.astype(np.float64) / np.maximum(signed.sum(1, keepdims=True), 1e-8)).astype(np.float32)

def data_for(folder):
    data = b.data()
    data['keys'] = F.normalize(tensor(c.load(folder / 'keys.npz')['keys']), dim=1)
    parent = c.panel.read_json('configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json')
    data['hashes'] = {k: v['sha256'] for k, v in parent['inputs'].items()}
    for name in ('teacher.pt', 'keys.npz', 'bags.npz', 'query.npz'):
        if (folder / name).exists():
            data['hashes']['active_teacher/' + name] = c.base.sha(folder / name)
    return data

def replay_root(out):
    pin = c.panel.read_json(PIN)
    folder = PARENT / 'teachers/response_complement146'
    assert c.base.sha(folder / 'teacher.pt') == pin['teacher']['checkpoint_sha256']
    assert c.base.sha(folder / 'keys.npz') == pin['teacher']['keys_sha256']
    assert c.base.sha(folder / 'bags.npz') == pin['teacher']['bags_sha256']
    arm = PARENT / 'arms/response_complement146_s123460'
    assert c.base.sha(arm / 'model.pt') == pin['per_seed']['123460']['checkpoint_sha256']
    data = data_for(folder)
    model = c.a.learning.initialize({'seed': 123460}, data)
    model.load_state_dict(torch.load(arm / 'model.pt', map_location='cuda', weights_only=False)['state_dict'])
    model.eval()
    predictions, _ = c.pop.predict(model, data)
    for split in c.a.SPLITS:
        for key, value in c.load(arm / (split + '.npz')).items():
            np.testing.assert_array_equal(value, predictions[split][key])
    c.write(out / 'baseline_replay.json', {'verified': True, 'maximum_absolute_error': 0., 'config': PIN})

def prepare(args):
    b.guard()
    args.out.mkdir(parents=True, exist_ok=False)
    replay_root(args.out)
    c.base.seed_all(123460)
    root = args.out / 'inputs'
    root.mkdir()
    source = PARENT / 'teachers/response_complement146/bags.npz'
    z = c.load(source)
    original = c.load(R / 'response64_bags.npz')
    transforms = c.load(PARENT / 'transforms.npz')
    a = c.load(R / 'response_targets.npz')
    family = c.load(R / 'family.npz')['family_fit']
    controls = c.load(R / 'controls/fit.npz')['current_control']
    summary = c.load(RAW / 'matched_control_residuals.npz')
    perts = c.load(R / 'descriptor.npz')['perts_fit']
    genes = c.load(R / 'labels/fit.npz')['response_gene_ids']
    np.testing.assert_array_equal(summary['response_gene_ids'], genes)
    lookup = {str(p): i for i, p in enumerate(summary['perturbation_labels'])}
    idx = np.array([lookup[str(p)] for p in perts])
    assert np.all(summary['split_labels'][idx].astype(str) == 'fit')
    # The control predictor stays frozen. Only privileged FIT teacher conditioning
    # receives an SVD of the already-frozen matched-control means in response space.
    ctrl_coeff = (tensor(summary['matched_control_means'][idx]) @ tensor(a['projection_rebuilt'])).cpu().numpy()
    center = ctrl_coeff.astype(np.float64).mean(0, keepdims=True)
    _, singular, vh = np.linalg.svd(ctrl_coeff.astype(np.float64) - center, full_matrices=False)
    components = vh[:64].T.astype(np.float32)
    signs = np.sign(components[np.argmax(abs(components), axis=0), np.arange(64)])
    components *= np.where(signs == 0, 1, signs)[None, :]
    scores = (ctrl_coeff - center.astype(np.float32)) @ components
    tail, tail_mean, tail_std = standardized(scores)
    active = singular[:64] > max(singular[0] * 1e-6, 1e-8)
    tail *= active[None, :]
    ctrl, ctrl_mean, ctrl_std = standardized(controls)
    # The archive's "semantic_default" was one-hot, not soft membership.
    cfg = ResponseBlockConfig(refit_scope='fit_only')
    rotation = blocks._fit_varimax(a['decoder_rebuilt'], cfg, device='cuda')
    graph = blocks._similarity_graph(blocks._signed_poles(a['rebuilt_fit'], rotation), cfg)
    labels16 = blocks._cluster_graph(graph, cfg)
    map16 = blocks._semantic_map(labels16, 16)
    labels8 = blocks._cluster_graph(graph, cfg.model_copy(update={'block_count': 8}))
    map8 = blocks._semantic_map(labels8, 8)
    rotated = a['rebuilt_fit'] @ rotation
    # Preserve the archived raw-hard16 / rotated-semantic16 / rotated-spectral8
    # application exactly, including the different coordinate frame for hard16.
    response_raw = np.concatenate([occupancy(a['rebuilt_fit'], map16),
                                   occupancy(rotated, map16), occupancy(rotated, map8)], axis=1)
    response, response_mean, response_std = standardized(response_raw)
    queries = {'family64': family, 'family_tail64': np.concatenate([family, tail], 1),
               'family_response40': np.concatenate([family, response], 1),
               'core84_response40': np.concatenate([ctrl, tail, response], 1)}
    for key, query in queries.items():
        assert np.isfinite(query).all()
        c.save(root / (key + '.npz'), query=query.astype(np.float32))
    # This inverse uses ALL210 coordinates, unlike the forbidden lossy64-D
    # reconstruction. Record orthogonality and a complete round-trip error.
    means = np.concatenate([original['response_mean'], transforms['response_mean']], 1)
    stds = np.concatenate([original['response_std'], transforms['response_std']], 1)
    full_scores = z['bags'] * stds[:, None, :] + means[:, None, :]
    full_scores[~z['masks']] = 0.
    basis = transforms['response_basis']
    orth_error = float(abs(basis.T.astype(np.float64) @ basis.astype(np.float64) - np.eye(210)).max())
    raw_response = (tensor(full_scores) @ tensor(basis.T.copy())).cpu().numpy()
    roundtrip = (tensor(raw_response) @ tensor(basis)).cpu().numpy()
    roundtrip_error = float(abs(roundtrip - full_scores).max())
    roundtrip_relative = float(np.linalg.norm(roundtrip - full_scores) / np.linalg.norm(full_scores))
    assert orth_error < 1e-6 and roundtrip_error < 1e-4 and roundtrip_relative < 1e-6, (orth_error, roundtrip_error, roundtrip_relative)
    cell_control = c.load(PARENT / 'teachers/frozen_cell_control20/bags.npz')
    np.testing.assert_array_equal(cell_control['masks'], z['masks'])
    np.testing.assert_array_equal(cell_control['cell_ids'], z['cell_ids'])
    ctrl_z = cell_control['bags'][:, :, 64:]
    ctrl_raw = ctrl_z * transforms['control_std'][:, None, :] + transforms['control_mean'][:, None, :]
    ctrl_raw[~z['masks']] = 0.
    os.link(source, root / 'response210.npz')
    c.save(root / 'response230.npz', bags=np.concatenate([z['bags'], ctrl_z], 2), masks=z['masks'], cell_ids=z['cell_ids'])
    norms = {}
    for key, raw in [('historical210', raw_response), ('historical230', np.concatenate([raw_response, ctrl_raw], 2))]:
        flat = raw.reshape(-1, raw.shape[-1])
        mean = flat.mean(0, keepdims=True).astype(np.float32)
        std = np.maximum(flat.std(0, keepdims=True), 1e-6).astype(np.float32)
        bags = ((raw - mean[:, None, :]) / std[:, None, :]).astype(np.float32)
        c.save(root / (key + '.npz'), bags=bags, masks=z['masks'], cell_ids=z['cell_ids'], mean=mean, std=std)
        norms[key] = {'padding_positions_in_normalization': int((~z['masks']).sum()), 'width': raw.shape[-1]}
    c.save(root / 'conditioning_transforms.npz', ctrl_coeff=ctrl_coeff, ctrl_coeff_mean=center,
           tail_components=components, tail_mean=tail_mean, tail_std=tail_std, tail_active=active,
           tail_singular_values=singular[:64], ctrl_mean=ctrl_mean, ctrl_std=ctrl_std,
           rotation=rotation, graph=graph, hard16_map=map16, semantic16_map=map16, spectral8_map=map8,
           response_mean=response_mean, response_std=response_std, perts_fit=perts)
    c.write(args.out / 'protocol.json', {
        'source_commit': os.environ['GITHUB_SHA'], 'github_run_id': os.environ['GITHUB_RUN_ID'],
        'baseline_config': PIN, 'single_factor_arms': SINGLE, 'coupled_contract_arms': JOINT,
        'FIT_used_for_fitting': True, 'TUNE_used_for_fitting': False, 'FIT_plus_TUNE_refit': False,
        'HOLD_response_truth_access_before_freeze': False,
        'selection': 'Best positive canonical TUNE delta versus promoted response210; confirm only the winner on two fixed student seeds. No minimum-effect cutoff.',
        'student': 'Frozen descriptor/objective/scorer/decoder/control path; retrain student16 per teacher',
        'controls': 'Existing cluster predictor, control20, program bank, matching anchors and gene shift remain frozen',
        'historical_contract': 'Additive four-head MIL; cell matched-response coefficients plus control coordinates; core plus structured response40 query; raw coefficient MSE plus gene MSE; teacher48',
        'legal_reconstruction_differences': ['Rebuilt FIT-only response basis and block/control-tail transforms',
            'Current20-D frozen predicted control state retained rather than old19-D state',
            'Privileged query features only for FIT teacher donors; no TUNE/HOLD response-cell teacher',
            'Clean deterministic current constructor and batch seed123551 retained for controlled comparisons',
            'Fixed teacher endpoints evaluated through deployable student TUNE instead of privileged TUNE teacher checkpoint selection'],
        'response40': 'raw-hard16 + rotated-semantic16(one-hot) + rotated-spectral8; FIT-only usage graph/varimax recipe',
        'complete210_inverse': {'orthogonality_max_error': orth_error, 'roundtrip_max_error': roundtrip_error, 'roundtrip_relative_error': roundtrip_relative, 'lossy_inverse': False},
        'historical_normalization': norms,
        'input_hashes': {str(p): c.base.sha(p) for p in [source, R/'response64_bags.npz', R/'response_targets.npz', R/'family.npz', R/'controls/fit.npz', RAW/'matched_control_residuals.npz', PARENT/'transforms.npz']},
    })
    c.write(args.out / 'runner_verification.json', {'verified': True, 'maximum_absolute_error': 0.,
        'scope': 'Exact promoted baseline replay; input-only preparation', 'source_commit': os.environ['GITHUB_SHA'], 'github_run_id': os.environ['GITHUB_RUN_ID']})
    print('CONTRACT_INPUTS_READY', orth_error, roundtrip_error, flush=True)

def fit_teacher(folder, objective, epochs, check_epoch10=False, historical_init=False):
    z = c.load(folder / 'bags.npz')
    q = c.load(folder / 'query.npz')['query']
    a = c.load(R / 'response_targets.npz')
    model = make_teacher(z['bags'].shape[-1], q.shape[1], historical_init)
    opt = torch.optim.AdamW(model.parameters(), lr=c.base.LR, weight_decay=c.base.WD, fused=True)
    query, bags, masks = tensor(q), tensor(z['bags']), tensor(z['masks'])
    coeff = tensor(a['rebuilt_fit'])
    mean = tensor(a['rebuilt_fit'].mean(0, keepdims=True))
    std = tensor(np.maximum(a['rebuilt_fit'].std(0, keepdims=True), 1e-6))
    target_z = (coeff - mean) / std
    decoder, matched = tensor(a['decoder_rebuilt']), tensor(a['matched_restored_fit'])
    rng = torch.Generator(device='cuda').manual_seed(123460 if historical_init else 123551)
    history = []
    def infer():
        return torch.cat([model(query[j:j+256], bags[j:j+256], masks[j:j+256])[0]
                          for j in range(0, len(query), 256)])
    for epoch in range(1, epochs + 1):
        model.eval()
        with torch.no_grad():
            lagged = infer()
        model.train()
        order = torch.randperm(len(query), generator=rng, device='cuda')
        running = np.zeros(5)
        for start in range(0, len(query), c.base.BATCH):
            ix = order[start:start+c.base.BATCH]
            key, head = model(query[ix], bags[ix], masks[ix])
            pred = head * std + mean if objective == 'current' else head
            logits = key @ lagged.T / .1
            logits[torch.arange(len(ix), device='cuda'), ix] = -1e9
            retr = torch.softmax(logits, 1) @ coeff
            mse = F.mse_loss(head, target_z[ix] if objective == 'current' else coeff[ix])
            gene = F.mse_loss(pred @ decoder.T, matched[ix])
            rmse = F.mse_loss((retr-mean)/std, target_z[ix])
            rcorr = 1-c.base.rowcorr_t(retr, coeff[ix]).mean()
            corr = 1-c.base.rowcorr_t(pred, coeff[ix]).mean()
            loss = mse + gene + rmse + .2*rcorr if objective == 'current' else mse + gene
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.base.GRAD_CLIP, error_if_nonfinite=True)
            opt.step()
            running += np.array([float(v.detach()) for v in (mse,gene,rmse,rcorr,corr)]) * len(ix)
        history.append({'epoch': epoch, 'FIT_terms': dict(zip(('head_MSE', 'gene_MSE', 'retrieval_MSE_standardized', 'retrieval_corr_loss', 'head_corr_loss'), (running/len(query)).tolist()))})
        if check_epoch10 and epoch == 10:
            original = torch.load(PARENT/'teachers/response_complement146/teacher.pt', map_location='cpu', weights_only=False)['state_dict']
            err = max(float(abs(model.state_dict()[k].cpu()-v).max()) for k,v in original.items())
            assert err == 0., err
            c.write(folder/'epoch10_parity.json', {'parameter_max_error': err})
        if epoch == 1 or epoch % 8 == 0 or epoch == epochs:
            print('CONTRACT_TEACHER', folder.name, objective, history[-1], flush=True)
    model.eval()
    with torch.no_grad():
        keys = infer().cpu().numpy()
    torch.save({'state_dict': {k:v.cpu() for k,v in model.state_dict().items()}, 'epoch':epochs}, folder/'teacher.pt')
    c.save(folder/'keys.npz', keys=keys)
    c.write(folder/'training.json', {'history':history, 'objective':objective, 'epochs':epochs,
        'TUNE_terms':None, 'TUNE_terms_reason':'No privileged TUNE teacher cells',
        'term_weights': [1.,1.,1.,.2,0.] if objective=='current' else [1.,1.,0.,0.,0.]})

def train_phase(args, specs):
    b.guard()
    inputs = Path(args.inputs) / 'inputs'
    parent_protocol = Path(args.inputs) / 'input_protocol.json'
    if not parent_protocol.exists():
        parent_protocol = Path(args.inputs) / 'protocol.json'
    c.write(args.out / 'input_protocol.json', c.panel.read_json(parent_protocol))
    truth = {k:c.load(R/'labels'/(k+'.npz'))['gene_delta'] for k in ('fit','tune')}
    rows = []
    for mode, (bag, query, objective, epochs) in specs.items():
        folder = args.out / 'teachers' / mode
        folder.mkdir(parents=True, exist_ok=False)
        os.link(inputs/(bag+'.npz'), folder/'bags.npz')
        os.link(inputs/(query+'.npz'), folder/'query.npz')
        historical_init = mode=='full_contract_clean_historical_rng'
        fit_teacher(folder, objective, epochs, check_epoch10=mode=='current_objective48', historical_init=historical_init)
        data = data_for(folder)
        s.SPECS[mode] = {}
        model, history = s.train(data, mode, 123460)
        row = s.record(args, model, data, mode, 123460, truth, history)
        row.update(changed_components={'teacher_bag':bag, 'teacher_query':query, 'teacher_objective':objective, 'teacher_epochs':epochs},
                   teacher_checkpoint_sha256=c.base.sha(folder/'teacher.pt'), teacher_keys_sha256=c.base.sha(folder/'keys.npz'),
                   teacher_bags_sha256=c.base.sha(folder/'bags.npz'),teacher_query_sha256=c.base.sha(folder/'query.npz'))
        if historical_init:
            row['changed_components'].update(teacher_initialization='clean_historical_cell_first_constructor',teacher_batch_seed=123460)
        rows.append(row)
        c.write(args.out/'tune_records.json',rows)
    freeze(args.out, rows)

def freeze(out, rows):
    pin = c.panel.read_json(PIN)
    means = {r['variant']:r['tune_PD'] for r in rows}
    means['reference'] = pin['metrics']['canonical_TUNE']
    selected = max(means,key=means.get)
    c.write(out/'tune_freeze.json', {'selected':selected, 'mean_TUNE':means,
        'HOLD_truth_opened_for_new_arms':False,
        'promotion_gate_passed':selected!='reference',
        'prediction_hashes':{r['arm']:r['hold_prediction_sha256'] for r in rows}})
    c.write(out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'], 'github_run_id':os.environ['GITHUB_RUN_ID'],
        'baseline_config':PIN, 'FIT_used_for_fitting':True, 'TUNE_used_for_fitting':False,
        'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
        'arms':{r['variant']:r['changed_components'] for r in rows}})

def single(args):
    train_phase(args, SINGLE)

def joint(args):
    parent = Path(args.inputs)
    assert c.panel.read_json(parent/'runner_verification.json')['verified']
    assert c.panel.read_json(parent/'teacher_verification.json')['verified']
    assert {r['variant'] for r in c.panel.read_json(parent/'results.json')} == set(SINGLE)
    train_phase(args, JOINT)

def historical_rng(args):
    train_phase(args, {'full_contract_clean_historical_rng': ('historical230','core84_response40','historical',48)})

def evaluate(args):
    n.evaluate(args)

def confirm(args):
    b.guard()
    selection = c.panel.read_json('configs/direct_mil_teacher_contract_confirmation_2026-09-27.json')
    parent = Path(args.confirm)
    mode = selection['selected']
    assert parent.name == selection['github_run_id'] + '-1'
    canonical = next(r for r in c.panel.read_json(parent/'results.json') if r['variant']==mode)
    folder = parent/'teachers'/mode
    assert c.base.sha(folder/'keys.npz') == canonical['teacher_keys_sha256']
    assert c.base.sha(folder/'teacher.pt') == canonical['teacher_checkpoint_sha256']
    assert c.base.sha(folder/'bags.npz') == canonical['teacher_bags_sha256']
    assert c.base.sha(folder/'query.npz') == canonical['teacher_query_sha256']
    args.out.mkdir(parents=True,exist_ok=False)
    data = data_for(folder)
    truth = {k:c.load(R/'labels'/(k+'.npz'))['gene_delta'] for k in ('fit','tune')}
    rows=[]
    s.SPECS[mode]={}
    for seed in (123461,123462):
        model,history=s.train(data,mode,seed)
        row=s.record(args,model,data,mode,seed,truth,history)
        row.update({key:canonical[key] for key in ('changed_components','teacher_checkpoint_sha256','teacher_keys_sha256','teacher_bags_sha256','teacher_query_sha256')})
        rows.append(row)
    c.write(args.out/'tune_records.json',rows)
    freeze(args.out,rows)
    pin=c.panel.read_json(PIN)
    mean=float(np.mean([canonical['tune_PD']]+[r['tune_PD'] for r in rows]))
    result=c.panel.read_json(args.out/'tune_freeze.json')
    result.update(selected=mode if mean>pin['metrics']['mean_TUNE'] else 'reference',
                  mean_TUNE={mode:mean,'reference':pin['metrics']['mean_TUNE']},
                  promotion_gate_passed=mean>pin['metrics']['mean_TUNE'],
                  canonical_selection=selection)
    c.write(args.out/'tune_freeze.json',result)

def verify(args):
    n.verify(args)
    parent = Path(args.confirm) if args.confirm else args.out
    for row in c.panel.read_json(args.out/'results.json'):
        folder = parent/'teachers'/row['variant']
        z = c.load(folder/'bags.npz')
        q = c.load(folder/'query.npz')['query']
        model = make_teacher(z['bags'].shape[-1],q.shape[1], row['variant']=='full_contract_clean_historical_rng')
        model.load_state_dict(torch.load(folder/'teacher.pt',map_location='cuda',weights_only=False)['state_dict'])
        model.eval()
        with torch.no_grad():
            keys = torch.cat([model(tensor(q[j:j+256]),tensor(z['bags'][j:j+256]),tensor(z['masks'][j:j+256]))[0]
                              for j in range(0,len(q),256)]).cpu().numpy()
        np.testing.assert_array_equal(keys,c.load(folder/'keys.npz')['keys'])
    c.write(args.out/'teacher_verification.json',{'verified':True,'maximum_absolute_error':0.})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('prepare','single','joint','historical_rng','confirm','evaluate','verify'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--inputs')
    parser.add_argument('--confirm')
    args=parser.parse_args()
    globals()[args.phase](args)

if __name__=='__main__':
    main()
