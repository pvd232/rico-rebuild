"""Bounded integration of two pinned Direct-MIL streams, with serving replay.

The population/prior stream owns the output basis, donor values, truth and
control readout. The FiLM stream owns the neural architecture and optimizer
recipe. Teacher response preprocessing intentionally retains the former's
recorded current-QC contract. No source checkpoint supervises new training.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments import direct_mil_metric_tuning as recipe
from rico.domain import single_ppi_direct_mil as reference
from rico.domain import unified_direct_mil as serving

exp, engine, core, base, fade = recipe.exp, recipe.engine, recipe.core, recipe.base, recipe.fade
sha, write, cpu = core.sha, core.write, core.cpu
ROOT = Path('/home/machina/rico-controlstate-stopping-experiment')
INPUTS = ROOT / 'direct_mil_integration_inputs_20260929'
A = INPUTS / 'a'
B = INPUTS / 'b'
SPLITS = ('fit', 'tune', 'hold')


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def tensor(value, device):
    return torch.as_tensor(value, device=device)


class IntegrationGraph(exp.EpisodeGraph):
    """Rebuild graph response seeds and KNN donors in the new FIT frame."""

    def __init__(self, features, memory, template, topology, out):
        device = memory.device
        with np.load(topology, allow_pickle=False) as z:
            nodes = {s: tensor(z['nodes_' + s], device) for s in SPLITS}
        roots = torch.cat([nodes[s][:, 0] for s in SPLITS])
        n = len(roots)
        assert torch.equal(roots.sort().values, torch.arange(n, device=device))
        family = torch.empty(n, 64, device=device)
        for s in SPLITS:
            family[nodes[s][:, 0]] = features[s][:, :64]
        ff = features['fit'][:, :64]
        normalized = F.normalize((family - ff.mean(0)) / ff.std(0, unbiased=False).clamp_min(1e-6), dim=1)
        self.similarity = normalized @ normalized[nodes['fit'][:, 0]].T
        self.nodes = nodes['fit']
        self.row_for_node = torch.full((n,), -1, dtype=torch.long, device=device)
        self.row_for_node[nodes['fit'][:, 0]] = torch.arange(len(ff), device=device)
        _, _, vh = np.linalg.svd(memory.cpu().numpy().astype(np.float64), full_matrices=False)
        basis = vh[:64].T.astype(np.float32)
        coords = memory.cpu().numpy() @ basis
        mean, std = coords.mean(0), np.maximum(coords.std(0), 1e-6)
        self.values = tensor((coords - mean) / std, device)
        self.n = len(ff)
        self.graphs = {}
        for s in SPLITS:
            local = nodes[s]
            logits = self.similarity[local].clone()
            if s == 'fit':
                idx = torch.arange(self.n, device=device)
                logits.scatter_(2, idx[:, None, None].expand(-1, 21, 1), -torch.inf)
            top = logits.topk(16, dim=-1)
            proxy = ((top.values / .18).softmax(-1)[..., None] * self.values[top.indices]).sum(2)
            row = self.row_for_node[local]
            observed = row >= 0
            if s == 'fit':
                observed &= row != idx[:, None]
            assert not observed[:, 0].any()
            seed = torch.where(observed[..., None], self.values[row.clamp_min(0)], proxy)
            self.graphs[s] = {**template[s], 'seed': seed, 'observed': observed}
        np.savez_compressed(out / 'graph_response_projection.npz', basis=basis, mean=mean, std=std)


def load_data(out, device):
    audit = json.loads((INPUTS / 'audit.json').read_text())
    for rel, record in audit['files'].items():
        if rel.startswith(('teacher_', 'b/')) or rel == 'b_reference':
            continue
        assert sha(A / rel) == record['sha256'], rel
    committed = json.loads(Path('reports/fresh_response_20260927/model_manifest.json').read_text())
    for name in ('fit_inputs.pt', 'inference_context.pt', 'graph_tensors.pt', 'evaluation_arrays.npz'):
        assert sha(B / name) == committed['files_sha256'][name], name
    b_data = core.load_saved(B, device)
    teacher, old_context, template = b_data[:3]
    manifest = json.loads((B / 'input_manifest.json').read_text())['files']
    topology = B / 'graph_topology_and_donors.npz'
    assert sha(topology) == manifest['graph_topology_and_donors']['sha256']
    old_axis = arrays(B / 'evaluation_arrays.npz')
    identity = arrays(A / 'identities/split_go_learned/identity.npz')
    perts = {s: identity['perts_' + s] for s in SPLITS}
    for s in SPLITS:
        np.testing.assert_array_equal(perts[s], old_axis['perts_' + s])
    features = {s: tensor(identity['identity_' + s], device) for s in SPLITS}
    response = arrays(A / 'parent/fixed/response_targets.npz')
    archived = arrays(A / 'parent/archive/36304741914/teacher_inputs.npz')
    np.testing.assert_array_equal(response['current_fit'], teacher['memory'].cpu().numpy())
    bag_error = float(np.max(np.abs(archived['old_bags'] - teacher['bag'].cpu().numpy())))
    teacher = dict(teacher)
    teacher.update(bag=tensor(archived['old_bags'], device), mask=tensor(archived['masks'], device),
        identity=torch.cat((features['fit'][:, :64], teacher['identity'][:, 64:]), 1),
        decoder=tensor(response['decoder_current'], device), matched=tensor(response['matched_current_fit'], device))
    memory = tensor(response['rebuilt_fit'], device)
    episode = IntegrationGraph(features, memory, template, topology, out)
    fit = dict(teacher)
    fit.update(memory=memory, mean=memory.mean(0), std=memory.std(0, unbiased=False).clamp_min(1e-6),
               features=features['fit'], graph=episode.graphs['fit'])
    decoder = arrays(A / 'parent/fixed/decoder.npz')['decoder']
    np.testing.assert_array_equal(decoder, response['decoder_rebuilt'])
    shifts = arrays(A / 'parent/fixed/shifts.npz')
    truth, gene_ids = {}, None
    for s in ('tune', 'hold'):
        z = arrays(A / ('parent/labels/' + s + '.npz'))
        np.testing.assert_array_equal(perts[s], z['perts'])
        if gene_ids is not None:
            np.testing.assert_array_equal(gene_ids, z['response_gene_ids'])
        gene_ids, truth[s] = z['response_gene_ids'], z['gene_delta']
        assert int(z['control_count']) == 10576
    meta = json.loads((A / 'identities/split_go_learned/metadata.json').read_text())
    result = dict(features=features, perts=perts, teacher=teacher, fit=fit, episode=episode,
        graph=episode.graphs, decoder=decoder, shifts=shifts, truth=truth, gene_ids=gene_ids,
        interaction_scalar=meta['interaction_scalar'], b_data=b_data)
    write(out / 'input_contract.json', dict(a_snapshot=audit['snapshot'], a_files=audit['files'],
        teacher_bag_difference_from_b_max=bag_error, teacher_input='A archived old_bags exactly',
        teacher_target='current_fit, decoder_current, matched_current_fit',
        student_target='rebuilt_fit', graph_response='New SVD64 from rebuilt_fit',
        teacher_condition='A non-interaction64 plus B predicted Control64',
        student_features='A non-interaction64 plus intact interaction112/FIT_RMS, then learned G64',
        metric='Shared192 on response128 and non-interaction64; no additive family score',
        PPI_scope='Non-interaction64 excludes PPI; interaction112 and original spectral topology remain separate overlapping evidence paths',
        readout='coefficients @ rebuilt_decoder.T + shift_ridge10000; gain1',
        train_splits=['fit'], perts={s: len(perts[s]) for s in SPLITS}))
    return result


def baselines(data, out, device):
    rows = {}
    model = reference.load_student(A / 'arms/split_go_learned_e16_s123460/model.pt', device)
    keys = tensor(arrays(A / 'teachers/split_go_learned/keys.npz')['keys'], device)
    errors = {}
    for s in ('tune', 'hold'):
        p = reference.predict_coefficients(model, data['features'][s], data['features']['fit'], keys,
            data['fit']['memory'], temperature=.2, family_weight=4.)
        old = arrays(A / ('arms/split_go_learned_e16_s123460/' + s + '.npz'))
        error = float(np.max(np.abs(p['coefficients'] - old['coefficients'])))
        assert error < 2e-6, error
        gene = reference.decode_coefficients(p['coefficients'], data['decoder'], data['shifts'][s])
        rows['a_' + s] = float(core.pearson_delta(gene, data['truth'][s]))
        errors[s] = error
    assert abs(rows['a_hold'] - .5909288701408428) < 1e-7, rows
    b = recipe.make_model(device, 'matrix_lr003', 123460, 123460)
    payload = torch.load(INPUTS / 'b_reference.pt', map_location=device, weights_only=True)
    b.load_state_dict(payload['state_dict'])
    metric, predictions, _ = core.evaluate(b, *data['b_data'])
    assert abs(metric['hold_PD'] - .5794729497141041) < 1e-7, metric
    for s in ('tune', 'hold'):
        rows['b_original_' + s] = metric[s + '_PD']
        rows['b_common_truth_' + s] = float(core.pearson_delta(predictions[s]['gene_delta'], data['truth'][s]))
    write(out / 'baseline_replay.json', dict(scores=rows, a_coefficient_max_errors=errors,
        b_original_score_replayed=True, same_truth_comparison='a_* versus b_common_truth_*'))
    print('BASELINES', json.dumps(rows), flush=True)
    return rows


def make_model(data, device, seed, variant='fc'):
    model = recipe.make_model(device, 'matrix_lr003', seed, seed)
    with torch.no_grad():
        model.student.student.body[0].weight[:, 64:176].div_(data['interaction_scalar'])
    if variant in ('teacher_prior', 'full_prior'):
        encoder = model.teacher.encoder
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for owner, name in ((encoder.identity_query, '0'), (encoder, 'gamma')):
                old = owner[int(name)] if name == '0' else getattr(owner, name)
                new = torch.nn.Linear(240, old.out_features, device=device)
                with torch.no_grad():
                    new.weight.zero_(); new.weight[:, :128].copy_(old.weight); new.bias.copy_(old.bias)
                if name == '0':
                    owner[0] = new
                else:
                    setattr(owner, name, new)
    if variant in ('metric_prior', 'full_prior'):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            model.biology = torch.nn.Linear(176, 64, bias=False, device=device)
            origin = torch.zeros(64, 176, device=device); origin[:, :64] = torch.eye(64, device=device)
            with torch.no_grad():
                model.biology.weight.copy_(origin)
            model.register_buffer('biology_origin', origin)
    return model


def retrieve(model, fit, keys, query, indices=None, hidden=None, query_features=None, memory=None):
    features = fit['features'] if query_features is None else query_features
    query_identity = features if indices is None else features[indices]
    donor_identity = fit['features']
    if hasattr(model, 'biology'):
        qf, kf = model.biology(query_identity), model.biology(donor_identity)
    else:
        qf, kf = query_identity[:, :64], donor_identity[:, :64]
    logits = model.embed(query, qf) @ model.embed(keys, kf).T / model.log_temperature.exp()
    if hidden is not None:
        logits = logits.masked_fill(hidden[None], -torch.inf)
    if indices is not None:
        logits = logits.scatter(1, indices[:, None], -torch.inf)
    weights = logits.softmax(1)
    return weights @ (fit['memory'] if memory is None else memory), weights


def student_terms(model, fit, keys, idx, epoch, episode, hidden):
    query = exp.student_query(model, fit, idx, episode, hidden)
    prediction, _ = retrieve(model, fit, keys, query, idx, hidden)
    coefficient = F.mse_loss(prediction, fit['memory'][idx])
    corr = 1 - base.rowcorr_t(prediction, fit['memory'][idx]).mean()
    alignment = 1 - F.cosine_similarity(query, keys[idx], dim=1).mean()
    geometry = .1 * model.proximity()
    mse, penalty, _, _ = exp.varpro(model, fit)
    total = sum((coefficient, .2 * corr, alignment, geometry)) + .1 * (mse + penalty)
    biology = total.new_zeros(())
    if hasattr(model, 'biology'):
        biology = .1 * (model.biology.weight - model.biology_origin).square().sum() / 64
        total = total + biology
    parts = dict(retrieval_coefficient=coefficient, retrieval_correlation_raw=corr,
        retrieval_correlation_weighted=.2*corr, alignment_raw=alignment, alignment_weighted=alignment,
        reconstruction_raw=mse, reconstruction_weighted=.1*mse, decoder_ridge_raw=penalty,
        decoder_ridge_weighted=.1*penalty, metric_regularization=geometry,
        biology_projection_regularization=biology, total=total)
    return total, parts


def optimizer(model):
    opt = recipe.optimizer(model, 'matrix_lr003')
    if hasattr(model, 'biology'):
        opt.add_param_group(dict(params=list(model.biology.parameters()), lr=.001, weight_decay=.0001))
    return opt


def preflight(model, data, out):
    fit, episode = data['fit'], data['episode']
    idx = torch.arange(128, device=fit['memory'].device)
    hidden = episode.hide(idx, torch.Generator(device=idx.device).manual_seed(9417))
    masked = episode.build(fit, idx, hidden)
    poison = episode.values.clone(); poison[hidden] += 100
    other = episode.build(fit, idx, hidden, values=poison)
    assert torch.equal(masked['seed'], other['seed'])
    rebuilt = episode.build(fit, idx)
    assert torch.equal(rebuilt['seed'], fit['graph']['seed'][idx])
    model.teacher.requires_grad_(False)
    with torch.no_grad():
        keys, _ = core.teacher_outputs(model, data['teacher'])
    initial, _ = student_terms(model, fit, keys, idx, 1, episode, hidden)
    original, _ = recipe.terms(model, fit, keys, idx, 'matrix_lr003', 1, episode, hidden)
    torch.testing.assert_close(initial, original, atol=1e-7, rtol=1e-6)
    opt = optimizer(model)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss, _ = student_terms(model, fit, keys, idx, 1, episode, hidden)
        loss.backward()
        assert all(p.grad is None for p in model.teacher.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
    checks = {name: float(p.grad.norm()) for name, p in model.named_parameters()
              if name in ('matrix', 'log_temperature', 'student.msg.weight', 'student.text_projection.weight')}
    assert all(v > 0 for v in checks.values()), checks
    query = exp.student_query(model, fit, idx, episode, hidden)
    p, weights = retrieve(model, fit, keys, query, idx, hidden)
    values = fit['memory'].clone(); values[hidden] += 100
    other, _ = retrieve(model, fit, keys, query, idx, hidden, memory=values)
    assert torch.equal(p, other) and float(weights[:, hidden].abs().max()) == 0
    write(out / 'preflight.json', dict(passed=True, hidden_donor_poison_invariant=True,
        ordinary_graph_parity=True, teacher_frozen=True, trained_path_gradient_norms=checks))


@torch.no_grad()
def evaluate(model, data, keys):
    model.eval(); rows, predictions = {}, {}
    for s in ('tune', 'hold'):
        x = data['features'][s]
        q = model.query(x, data['graph'][s])
        coefficients, weights = retrieve(model, data['fit'], keys, q, query_features=x)
        c = coefficients.cpu().numpy()
        gene = reference.decode_coefficients(c, data['decoder'], data['shifts'][s])
        rows[s + '_PD'] = float(core.pearson_delta(gene, data['truth'][s]))
        rows[s + '_effective_donors'] = float((-(weights * weights.clamp_min(1e-30).log()).sum(1)).exp().mean())
        predictions[s] = dict(coefficients=c, gene_delta=gene)
    rows['temperature'] = float(model.log_temperature.exp())
    return rows, predictions


def export(model, data, keys, folder):
    folder.mkdir()
    torch.save(serving.export_state(model), folder / 'student.pt')
    inputs = dict(features={s: data['features'][s] for s in ('tune', 'hold')},
        graphs={s: data['graph'][s] for s in ('tune', 'hold')},
        perts={s: data['perts'][s].tolist() for s in ('tune', 'hold')},
        fit_perts=data['perts']['fit'].tolist(), gene_ids=data['gene_ids'].tolist(),
        fit_family=data['features']['fit'][:, :64], keys=keys, memory=data['fit']['memory'],
        fit_identity=data['features']['fit'],
        decoder=tensor(data['decoder'], keys.device),
        shifts={s: tensor(data['shifts'][s], keys.device) for s in ('tune', 'hold')})
    torch.save(cpu(inputs), folder / 'inputs.pt')
    write(folder / 'manifest.json', dict(schema='rico.unified_direct_mil.catalog.v1',
        sha256={n: sha(folder / n) for n in ('student.pt', 'inputs.pt')},
        readout_gain=1., control_shift_ridge=10000, active_students=1,
        scope='Pinned catalog; no arbitrary-new-gene feature service',
        source_commit=os.environ.get('GITHUB_SHA'), training_only_inputs_excluded=True))
    manifest = json.loads((folder / 'manifest.json').read_text())
    manifest['identity_projection'] = hasattr(model, 'biology')
    write(folder / 'manifest.json', manifest)


def run(out, seed, variant='fc'):
    out.mkdir(parents=True, exist_ok=False)
    exp.RIDGE = .01
    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device('cuda')
    base.seed_all(seed)
    data = load_data(out, device)
    baseline = baselines(data, out, device)
    if variant in ('teacher_prior', 'full_prior'):
        data['teacher']['identity'] = torch.cat((data['teacher']['identity'], data['features']['fit'][:, 64:]), 1)
    contract = json.loads((out / 'input_contract.json').read_text())
    contract['variant'] = variant
    if variant in ('teacher_prior', 'full_prior'):
        contract['teacher_condition'] = 'FiLM [non-interaction64, predicted Control64, interaction112]; added PPI columns initialized to zero'
    if variant in ('metric_prior', 'full_prior'):
        contract['metric'] = 'Shared192 on response128 and learned biology176->64; initial [I64,0], anchor0.1/64; no additive family logit'
    write(out / 'input_contract.json', contract)
    write(out / 'protocol.json', dict(seed=seed, variant=variant, source_commit=os.environ.get('GITHUB_SHA'),
        source_a='8f06a253a875402e2ef944bfe4cd754436a62467', source_b='5a24c45d7fbe64a57beab8237066f71284a004f4',
        teacher_epochs=15, student_epochs=32, primary_endpoint=32, diagnostic_endpoint=16,
        fresh_initialization=True, old_prediction_supervision=False, ensemble=False,
        HOLD_is_adaptive_development=True, HOLD_used_for_epoch_selection=False,
        graph='Original spectral topology; rebuilt FIT response seeds and non-interaction KNN',
        raw210_cell_inputs=False, production_promotion=False))
    probe = make_model(data, device, seed, variant)
    preflight(probe, data, out)
    del probe
    model = make_model(data, device, seed, variant)
    coordinates, target = fade.response_targets(data['teacher'], out)
    state = engine.train_teacher(model, data['teacher'], target, coordinates, out / 'teacher', seed, 128)
    model.teacher.load_state_dict(state)
    model.teacher.requires_grad_(False)
    model.teacher.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        keys, _ = core.teacher_outputs(model, data['teacher'])
    opt = optimizer(model)
    order_gen = torch.Generator(device=device).manual_seed(recipe.prior.SEED + 29)
    episode_gen = torch.Generator(device=device).manual_seed(recipe.prior.SEED + 6731)
    logs, rows = [], []
    for epoch in range(1, 33):
        lr = .001 if epoch <= 8 else (.0003 if epoch <= 16 else .0001)
        for group, rate in zip(opt.param_groups, (1., .03, .1, 1.)):
            group['lr'] = lr * rate
        model.train(); model.teacher.eval()
        order = torch.randperm(len(keys), generator=order_gen, device=device)
        sums = {}
        for start in range(0, len(order), 128):
            idx = order[start:start + 128]
            hidden = data['episode'].hide(idx, episode_gen)
            opt.zero_grad(set_to_none=True)
            loss, parts = student_terms(model, data['fit'], keys, idx, epoch, data['episode'], hidden)
            loss.backward()
            assert all(p.grad is None for p in model.teacher.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.) + len(idx) * float(v.detach())
        logs.append(dict(epoch=epoch, lr=lr, losses={k: v / len(keys) for k, v in sums.items()}))
        write(out / 'student_losses.json', logs)
        if epoch in (16, 32):
            assert recipe.cross.equal_state(cpu(model.teacher.state_dict()), state)
            metrics, predictions = evaluate(model, data, keys)
            row = dict(epoch=epoch, seed=seed, variant=variant, **metrics, delta_vs_a=metrics['hold_PD'] - baseline['a_hold'])
            rows.append(row)
            for s, values in predictions.items():
                np.savez_compressed(out / f'prediction_e{epoch}_{s}.npz', **values)
            torch.save(dict(state_dict=cpu(model.state_dict()), seed=seed, epoch=epoch), out / f'checkpoint_e{epoch}.pt')
            print('RESULT', json.dumps(row), flush=True)
    export(model, data, keys, out / 'bundle')
    write(out / 'results.json', dict(rows=rows, baseline=baseline, primary=rows[-1],
        old_predictor_supervision=False, teacher_frozen_verified=True, production_promoted=False))
    for name in ('src/rico/domain/unified_direct_mil.py', 'src/rico/experiments/direct_mil_integration.py',
                 'tools/direct_mil_integration_audit.py', '.github/workflows/direct-mil-integration.yml',
                 'tools/verify_direct_mil_serving.py', 'tools/publish_direct_mil_integration.py'):
        dest = out / 'code' / name; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(name, dest)


def verify(out):
    torch.backends.mha.set_fastpath_enabled(False)
    model, inputs, manifest = serving.load_bundle(out / 'bundle', 'cuda')
    errors, scores = {}, {}
    for s in ('tune', 'hold'):
        actual = serving.predict_catalog(model, inputs, s)
        expected = arrays(out / f'prediction_e32_{s}.npz')
        errors[s] = {k: float(np.max(np.abs(actual[k].cpu().numpy() - expected[k])))
                     for k in ('coefficients', 'gene_delta')}
        assert errors[s]['coefficients'] < 1e-6 and errors[s]['gene_delta'] < 3e-6, errors
        truth = arrays(A / ('parent/labels/' + s + '.npz'))['gene_delta']
        scores[s] = float(core.pearson_delta(actual['gene_delta'].cpu().numpy(), truth))
    write(out / 'runner_verification.json', dict(verified=True, fresh_process=True, errors=errors,
        max_error=max(v for group in errors.values() for v in group.values()), scores=scores,
        inference_requires_teacher_cells=False, inference_requires_query_responses=False,
        inference_requires_experiment_imports=False, scope=manifest['scope']))
    print('VERIFIED', json.dumps(errors), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('run', 'verify'))
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--seed', type=int, default=123460)
    p.add_argument('--variant', choices=('fc', 'teacher_prior', 'metric_prior', 'full_prior'), default='fc')
    args = p.parse_args()
    run(args.out, args.seed, args.variant) if args.phase == 'run' else verify(args.out)


if __name__ == '__main__':
    main()
