"""Bounded complete-recipe transfer on the immutable, fully aligned MIL base.

B's FiLM, fading response anchor, episodic donors, VarPro and slow shared metric
are retained. A's population, normalization, full biological identity, response
frame and readout remain authoritative. This is a package test, not attribution
of its individual components. Teacher fitting and student distillation are staged.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_staged_graph as stage

c, f, parent = stage.c, stage.f, stage.parent
SOURCE = stage.ROOT / 'direct_mil_staged_graph/36536836028-1'
CONTROL = stage.ROOT / 'film_single_refine/36338557029-1/fc_identity.npz'
CONTROL_SHA = '59edbc46a8ed59eb298a0826c96c11aa92affb5b02306c7751aa5e1418d6af53'
SOURCE_REVISION = '08c07edeb301b05416b616f68b33aa347955158e10a476bbe924bd5fc3f57fe9'
SEED = 123460
SPLITS = stage.SPLITS


def emit(tag, value):
    print(tag, json.dumps(value), flush=True)


def copy_link(src, dst):
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    parent.link_copy(Path(src), dst)
    return str(dst)


class FilmTeacher(nn.Module):
    def __init__(self, inputs, seed=SEED):
        super().__init__()
        self.encoder = parent.initialize_teacher(inputs, inputs, seed=seed)
        with torch.random.fork_rng(devices=[0]):
            old = self.encoder.identity_query[0]
            new = nn.Linear(240, old.out_features, device='cuda')
            with torch.no_grad():
                new.weight.zero_(); new.weight[:, :176].copy_(old.weight)
                new.bias.copy_(old.bias)
            self.encoder.identity_query[0] = new
            self.gamma = nn.Linear(240, 128, device='cuda')
            nn.init.zeros_(self.gamma.weight); nn.init.zeros_(self.gamma.bias)

    def forward(self, identity, bag, mask):
        e = self.encoder
        value = (1. + self.gamma(identity)[:, None]) * e.response_encoder(bag)
        value = value + e.identity_query(identity)[:, None]
        context, _ = e.cell_self_attn(value, value, value, key_padding_mask=~mask,
                                     need_weights=False)
        value = e.cell_attn_norm(value + context)
        logits = e.attn_w(torch.tanh(e.attn_v(value))).squeeze(-1)
        weights = torch.softmax(logits.masked_fill(~mask, -1.e9), 1)
        pooled = (weights[:, :, None] * value).sum(1)
        return F.normalize(pooled, dim=1), e.coeff_head(pooled)


class TransferStudent(nn.Module):
    def __init__(self, out, seed, graph_enabled):
        super().__init__()
        self.core = stage.initialize(out, seed, 'graph_genept')
        self.graph_enabled = graph_enabled
        self.matrix = nn.Parameter(torch.eye(192, device='cuda'))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(.115), device='cuda'))
        self.register_buffer('eye', torch.eye(192, device='cuda'))

    def query(self, features, graph):
        return self.core(features, graph) if self.graph_enabled else self.core.student(features)

    def embed(self, response, identity, *, detach_metric=False):
        biology = self.core.metric(identity)
        if detach_metric:
            biology = biology.detach()
        value = torch.cat((F.normalize(response, dim=1), F.normalize(biology, dim=1)), 1)
        matrix = self.matrix.detach() if detach_metric else self.matrix
        return F.normalize(F.linear(value, matrix), dim=1)

    def retrieve(self, query, identity, fit_identity, keys, memory, idx=None, hidden=None):
        logits = self.embed(query, identity) @ self.embed(keys, fit_identity).T
        logits = logits / self.log_temperature.exp()
        if hidden is not None:
            logits = logits.masked_fill(hidden[None], -torch.inf)
        if idx is not None:
            logits = logits.scatter(1, idx[:, None], -torch.inf)
        weights = logits.softmax(1)
        return weights @ memory, weights

    def penalty(self):
        return .1 * (self.matrix.T @ self.matrix - self.eye).square().sum() / 192


class EpisodeGraph:
    """Same exact eligible-top16 algorithm as B's EpisodeGraph, new FIT frame."""
    def __init__(self, out, ctx):
        with np.load(out/'graph/topology_and_donors.npz', allow_pickle=False) as z:
            nodes = {s: torch.as_tensor(z['nodes_'+s], device='cuda') for s in SPLITS}
        roots = torch.cat([nodes[s][:, 0] for s in SPLITS])
        assert torch.equal(roots.sort().values, torch.arange(len(roots), device='cuda'))
        family = torch.empty(len(roots), 64, device='cuda')
        for s in SPLITS:
            family[nodes[s][:, 0]] = ctx['student_features'][s][:, :64]
        fit = family[nodes['fit'][:, 0]]
        normalized = F.normalize((family-fit.mean(0))/fit.std(0, unbiased=False).clamp_min(1e-6), dim=1)
        self.similarity = normalized @ normalized[nodes['fit'][:, 0]].T
        self.nodes = nodes['fit']; self.n = len(fit)
        self.row = torch.full((len(roots),), -1, dtype=torch.long, device='cuda')
        self.row[nodes['fit'][:, 0]] = torch.arange(self.n, device='cuda')
        z = c.load(out/'graph/response_projection.npz')
        self.values = torch.as_tensor((ctx['memory'].cpu().numpy()@z['basis']-z['mean'])/z['std'], device='cuda')
        self.template = ctx['graph']['fit']

    def hide(self, idx, generator):
        hidden = torch.zeros(self.n, dtype=torch.bool, device='cuda'); hidden[idx] = True
        count = max(len(idx), math.ceil(.2*self.n))
        pool = torch.where(~hidden)[0]
        order = torch.randperm(len(pool), generator=generator, device='cuda')
        hidden[pool[order[:count-len(idx)]]] = True
        return hidden

    def build(self, idx, hidden=None, values=None):
        values = self.values if values is None else values
        nodes = self.nodes[idx]; logits = self.similarity[nodes].clone()
        logits.scatter_(2, idx[:, None, None].expand(-1, 21, 1), -torch.inf)
        if hidden is not None:
            logits.masked_fill_(hidden[None, None], -torch.inf)
        top = logits.topk(16, dim=-1)
        assert torch.isfinite(top.values).all()
        if hidden is not None:
            assert not hidden[top.indices].any()
        proxy = ((top.values/.18).softmax(-1)[..., None]*values[top.indices]).sum(2)
        row = self.row[nodes]; observed = (row >= 0) & (row != idx[:, None])
        if hidden is not None:
            observed &= ~hidden[row.clamp_min(0)]
        assert not observed[:, 0].any()
        seed = torch.where(observed[..., None], values[row.clamp_min(0)], proxy)
        return {**{k: v[idx] for k, v in self.template.items()}, 'seed': seed, 'observed': observed}


def load(out):
    ctx = stage.context(out)
    bags = c.load(out/'active/aligned_teacher_inputs.npz')
    np.testing.assert_array_equal(bags['perts_fit'], ctx['perts']['fit'])
    control = c.load(out/'control_identity.npz')['fit'][:, 64:]
    assert control.shape == (len(ctx['memory']), 64)
    identity = torch.cat((ctx['student_features']['fit'], torch.as_tensor(control, device='cuda')), 1)
    response = c.load(out/'active/parent/fixed/response_targets.npz')
    fit = dict(identity=identity, bag=torch.as_tensor(bags['new_bags'], device='cuda'),
               mask=torch.as_tensor(bags['masks'], device='cuda'), memory=ctx['memory'],
               decoder=torch.as_tensor(response['decoder_rebuilt'], device='cuda'),
               matched=torch.as_tensor(response['matched_restored_fit'], device='cuda'),
               mean=torch.as_tensor(response['rebuilt_fit'].mean(0), device='cuda'),
               std=torch.as_tensor(np.maximum(response['rebuilt_fit'].std(0), 1e-6), device='cuda'))
    np.testing.assert_array_equal(response['decoder_rebuilt'], ctx['decoder'])
    return ctx, fit, bags


def prepare(args):
    out = args.out; out.mkdir(parents=True, exist_ok=False)
    # Cached, already verified Viper stage result. Hard links never get mutated.
    sources = c.panel.read_json(SOURCE/'source_receipts.json')
    graph = c.panel.read_json(SOURCE/'graph/manifest.json')
    for row in sources['files']:
        assert c.base.sha(SOURCE/row['path']) == row['sha256'], row['path']
    for name, digest in graph['sha256'].items():
        assert c.base.sha(SOURCE/'graph'/name) == digest, name
    assert c.base.sha(CONTROL) == CONTROL_SHA
    for folder in ('active', 'reference', 'graph'):
        shutil.copytree(SOURCE/folder, out/folder, copy_function=copy_link)
    for name in ('source_receipts.json', 'graph_source_receipts.json', 'normalization_contract.json'):
        copy_link(SOURCE/name, out/name)
    copy_link(CONTROL, out/'control_identity.npz')
    # Source control tensor has the same split ordering as B's verified graph.
    with np.load(SOURCE/'sources_b/evaluation_arrays.npz', allow_pickle=False) as z:
        ident = c.load(out/'active/identities'/f.MODE/'identity.npz')
        for s in SPLITS:
            np.testing.assert_array_equal(z['perts_'+s], ident['perts_'+s])
    c.write(out/'input_reuse.json', dict(stage1_viper_revision=SOURCE_REVISION,
        source=str(SOURCE), control_source=str(CONTROL), control_sha256=CONTROL_SHA,
        all_base_hashes_verified=True, graph_hashes_verified=True, control='Pinned predicted Control64, already FIT-standardized'))
    c.write(out/'protocol.json', dict(source_commit=os.environ['GITHUB_SHA'],
        github_run_id=os.environ['GITHUB_RUN_ID'], teacher_seed=SEED, student_seed=SEED,
        variants=['package_no_graph', 'package_graph_genept'], primary_epoch=32, diagnostic_epoch=16,
        teacher_epochs=15, teacher='FiLM before attention; full A176 + predicted C64; A64-cell input and valid-cell normalization',
        anchor='Normalized SVD128 of standardized observed FIT210; weight1 epochs1-5, linear fade to0.1 at15',
        teacher_loss='B direct standardized coefficient MSE + gene MSE + LOO standardized retrieval MSE +0.2 raw coefficient correlation + fading anchor',
        teacher_optimizer='AdamW LR0.001, WD0.0001, batch128, clip5; detached bank refreshed every epoch',
        student_loss='Raw coefficient MSE +0.2 correlation +1 cosine alignment +0.1 Gram penalty +0.1 VarPro objective + A biological-head anchor',
        student_lr='0.001 epochs1-8,0.0003 epochs9-16,0.0001 epochs17-32',
        metric='W192 shared query/donor, identity init; temperature0.115; no additive family score',
        matrix_lr_multiplier=.03, temperature_lr_multiplier=.1, biology_lr_multiplier=3.,
        withholding='20% including current minibatch, same mask for retrieval, observed graph clamps and eligible top16 KNN',
        varpro='Full ordinary FIT graph each update; float64 exact affine solve; ridge0.01, unpenalized intercept; training-only',
        graph='Verified original two-hop spectral-G and unknown-node GenePT64; A-aligned response seeds',
        preserved='A176 identity, historical treated/current controls, splits,5000 genes,210 donor values and decoder,shift ridge10000,gain1',
        integration_adaptations=['Teacher condition widened to176+64 rather than dropping interaction112',
          'Shared scorer biological input is A learned H176->64 with its0.1 anchor and3xLR, rather than raw F64',
          'A student initialization and split zero graph-input affine preserved'],
        FIT_only=True, joint_teacher_student=False, HOLD_is_independent_test=False,
        screen='One canonical matched pair; report fixed32 primary and16 diagnostic; do not promote serving pins'))
    parent.baseline_replay(out)
    emit('PREPARED', {'source_reused': True, 'baseline': .5895896176869082})


@torch.no_grad()
def teacher_bank(model, fit):
    return torch.cat([model(fit['identity'][i:i+128], fit['bag'][i:i+128], fit['mask'][i:i+128])[0]
                      for i in range(0, len(fit['memory']), 128)])


def anchor_targets(fit, out):
    target = ((fit['memory']-fit['mean'])/fit['std']).cpu().numpy().astype(np.float64)
    _, singular, vt = np.linalg.svd(target, full_matrices=False)
    basis = vt[:128].T
    pivot = np.argmax(np.abs(basis), axis=0)
    signs = np.sign(basis[pivot, np.arange(128)]); signs[signs == 0] = 1.
    basis *= signs
    coordinates = target@basis
    coordinates /= np.maximum(np.linalg.norm(coordinates, axis=1, keepdims=True), 1e-12)
    c.save(out/'anchor_projection.npz', basis=basis, coordinates=coordinates, singular=singular)
    return torch.as_tensor(coordinates, dtype=torch.float32, device='cuda')


def teacher_loss(model, fit, bank, idx, coordinates, epoch):
    key, z = model(fit['identity'][idx], fit['bag'][idx], fit['mask'][idx])
    mem, mean, std = fit['memory'], fit['mean'], fit['std']
    logits = (key@bank.T/.1).scatter(1, idx[:, None], -torch.inf)
    pred = logits.softmax(1)@mem
    weight = 1. if epoch <= 5 else 1.-.9*(epoch-5)/10
    terms = dict(direct_coefficient=F.mse_loss(z, (mem[idx]-mean)/std),
        direct_gene=F.mse_loss((z*std+mean)@fit['decoder'].T, fit['matched'][idx]),
        retrieval_coefficient=F.mse_loss((pred-mean)/std, (mem[idx]-mean)/std),
        retrieval_correlation=.2*(1-c.base.rowcorr_t(pred, mem[idx]).mean()),
        anchor=weight*(1-F.cosine_similarity(key, coordinates[idx], dim=1).mean()))
    return sum(terms.values()), terms


def optimizer(model):
    parameters = list(model.core.student.parameters())
    if model.graph_enabled:
        parameters += model.core.graph_parameters()
    return torch.optim.AdamW([
        dict(params=parameters, lr=.001, weight_decay=.0001, multiplier=1.),
        dict(params=[model.matrix], lr=.00003, weight_decay=0., multiplier=.03),
        dict(params=[model.log_temperature], lr=.0001, weight_decay=0., multiplier=.1),
        dict(params=model.core.metric.parameters(), lr=.003, weight_decay=.0001, multiplier=3.),
    ], fused=True)


def varpro(query, target, differentiable=False):
    q, t = query.double(), target.double()
    qm, tm = q.mean(0), t.mean(0); x, y = q-qm, t-tm
    normal = x.T@x/len(x) + .01*torch.eye(128, device='cuda', dtype=torch.float64)
    if differentiable:
        w = torch.linalg.solve(normal, x.T@y/len(x)); b = tm-qm@w
    else:
        with torch.no_grad():
            w = torch.linalg.solve(normal, x.T@y/len(x)); b = tm-qm@w
    return F.mse_loss(q@w+b, t) + .01*w.square().sum()/210


def student_loss(model, ctx, fit, keys, idx, episode, hidden):
    features = ctx['student_features']['fit']
    graph = episode.build(idx, hidden) if model.graph_enabled else None
    q = model.query(features[idx], graph)
    pred, weights = model.retrieve(q, features[idx], features, keys, fit['memory'], idx, hidden)
    assert float(weights[:, hidden].abs().max()) == 0.
    full = model.query(features, ctx['graph']['fit'])
    parts = dict(coefficient=F.mse_loss(pred, fit['memory'][idx]),
        correlation=.2*(1-c.base.rowcorr_t(pred, fit['memory'][idx]).mean()),
        alignment=1-F.cosine_similarity(q, keys[idx], dim=1).mean(),
        metric_regularization=model.penalty(), biology_regularization=model.core.anchor_loss(),
        reconstruction=.1*varpro(full, (fit['memory']-fit['mean'])/fit['std']))
    return sum(parts.values()), parts


def preflight(args):
    ctx, fit, bags = load(args.out); episode = EpisodeGraph(args.out, ctx)
    idx = torch.arange(128, device='cuda')
    hidden = episode.hide(idx, torch.Generator(device='cuda').manual_seed(SEED+7441))
    assert hidden[idx].all() and int(hidden.sum()) == math.ceil(.2*len(fit['memory']))
    graph = episode.build(idx, hidden)
    poisoned = episode.values.clone(); poisoned[hidden] += 1000.
    assert torch.equal(graph['seed'], episode.build(idx, hidden, poisoned)['seed'])
    torch.testing.assert_close(episode.build(idx)['seed'], ctx['graph']['fit']['seed'][idx], rtol=0, atol=0)
    old = parent.initialize_teacher(bags, bags).eval(); teacher = FilmTeacher(bags).eval()
    with torch.no_grad():
        before = old(fit['identity'][:8, :176], fit['bag'][:8], fit['mask'][:8])
        after = teacher(fit['identity'][:8], fit['bag'][:8], fit['mask'][:8])
        error = max(float((a-b).abs().max()) for a,b in zip(before, after))
        assert error < 2e-6, error
        keys = teacher_bank(teacher, fit)
    coordinates = anchor_targets(fit, args.out)
    loss, _ = teacher_loss(teacher, fit, keys, idx, coordinates, 1)
    loss.backward()
    grads = dict(gamma=float(teacher.gamma.weight.grad.norm()),
        control=float(teacher.encoder.identity_query[0].weight.grad[:, 176:].norm()),
        interaction=float(teacher.encoder.identity_query[0].weight.grad[:, 64:176].norm()))
    assert all(v > 0 for v in grads.values()), grads
    models = [TransferStudent(args.out, SEED, flag) for flag in (False, True)]
    with torch.no_grad():
        q0 = models[0].query(ctx['student_features']['fit'], ctx['graph']['fit'])
        q1 = models[1].query(ctx['student_features']['fit'], ctx['graph']['fit'])
        assert torch.equal(q0, q1)
        p0, _ = models[0].retrieve(q0, ctx['student_features']['fit'], ctx['student_features']['fit'], keys, fit['memory'])
        p1, _ = models[1].retrieve(q1, ctx['student_features']['fit'], ctx['student_features']['fit'], keys, fit['memory'])
        assert torch.equal(p0, p1)
    # Exact stationary readout and differentiating-through-solve must agree.
    q = q0[:32].detach().clone().requires_grad_(); target = ((fit['memory']-fit['mean'])/fit['std'])[:32]
    ga = torch.autograd.grad(varpro(q, target), q)[0]
    gb = torch.autograd.grad(varpro(q, target, True), q)[0]
    envelope_error = float((ga-gb).abs().max()); assert envelope_error < 1e-6
    model = models[1]; opt = optimizer(model); student_grads = []
    for _ in range(3):
        loss, _ = student_loss(model, ctx, fit, keys, idx, episode, hidden)
        opt.zero_grad(set_to_none=True); loss.backward()
        student_grads.append({n:float(p.grad.norm()) for n,p in model.named_parameters()
            if n in ('core.graph_input.weight','core.msg.weight','core.alpha_logit','core.text_projection.weight','core.metric.weight','matrix','log_temperature') and p.grad is not None})
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True); opt.step()
    assert len(student_grads[-1]) == 7 and all(v > 0 for v in student_grads[-1].values())
    with torch.no_grad():
        q = model.query(ctx['student_features']['fit'][idx], graph)
        pred, _ = model.retrieve(q, ctx['student_features']['fit'][idx], ctx['student_features']['fit'], keys, fit['memory'], idx, hidden)
        bad_keys = keys.clone(); bad_keys[hidden] += 1000.
        bad_memory = fit['memory'].clone(); bad_memory[hidden] += 1000.
        other, _ = model.retrieve(q, ctx['student_features']['fit'][idx], ctx['student_features']['fit'], bad_keys, bad_memory, idx, hidden)
        assert torch.equal(pred, other)
    result = dict(verified=True, hidden_donors=int(hidden.sum()), hidden_graph_and_retrieval_mutations_no_effect=True,
        unmasked_graph_exact=True, matched_initial_predictions_exact=True, teacher_initial_error=error,
        teacher_gradient_norms=grads, student_gradient_norms=student_grads, varpro_envelope_gradient_error=envelope_error)
    c.write(args.out/'preflight.json', result); emit('PREFLIGHT', result)


def teacher(args):
    ctx, fit, bags = load(args.out); model = FilmTeacher(bags)
    coords = torch.as_tensor(c.load(args.out/'anchor_projection.npz')['coordinates'], dtype=torch.float32, device='cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, fused=True)
    gen = torch.Generator(device='cuda').manual_seed(SEED+91)
    history = []; folder = args.out/'teacher'; folder.mkdir()
    for epoch in range(1, 16):
        model.eval(); bank = teacher_bank(model, fit); model.train()
        order = torch.randperm(len(bank), generator=gen, device='cuda'); sums = {}
        for start in range(0, len(bank), 128):
            idx = order[start:start+128]
            loss, parts = teacher_loss(model, fit, bank, idx, coords, epoch)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True); opt.step()
            for k,v in parts.items(): sums[k] = sums.get(k, 0.)+len(idx)*float(v.detach())
        row = dict(epoch=epoch, **{k:v/len(bank) for k,v in sums.items()}); history.append(row)
        c.write(folder/'history.json', history)
        if epoch in (1,5,10,15): emit('TEACHER', row)
    model.eval(); keys = teacher_bank(model, fit)
    torch.save(dict(state_dict=stage.cpu(model.state_dict()), epoch=15, seed=SEED), folder/'teacher.pt')
    c.save(folder/'keys.npz', keys=keys.cpu().numpy())
    emit('TEACHER_COMPLETE', dict(epochs=15, key_sha256=c.base.sha(folder/'keys.npz')))


@torch.no_grad()
def predict(model, ctx, keys):
    model.eval(); result = {}
    for split in SPLITS:
        x = ctx['student_features'][split]; q = model.query(x, ctx['graph'][split])
        idx = torch.arange(len(x), device='cuda') if split == 'fit' else None
        pred, _ = model.retrieve(q, x, ctx['student_features']['fit'], keys, ctx['memory'], idx)
        coeff = pred.cpu().numpy()
        result[split] = dict(coefficients=coeff, student_query=q.cpu().numpy(),
            gene_delta=coeff@ctx['decoder'].T+ctx['shifts'][split], perts=ctx['perts'][split])
    return result


def arm(args):
    ctx, fit, _ = load(args.out); episode = EpisodeGraph(args.out, ctx)
    keys = torch.as_tensor(c.load(args.out/'teacher/keys.npz')['keys'], device='cuda')
    model = TransferStudent(args.out, args.seed, args.graph); opt = optimizer(model)
    gen = torch.Generator(device='cuda').manual_seed(args.seed+29)
    episode_gen = torch.Generator(device='cuda').manual_seed(args.seed+7441)
    variant = 'package_graph_genept' if args.graph else 'package_no_graph'
    folder = args.out/'arms'/f'{variant}_s{args.seed}'; folder.mkdir(parents=True)
    history = []
    for epoch in range(1, 33):
        lr = .001 if epoch <= 8 else (.0003 if epoch <= 16 else .0001)
        for group in opt.param_groups: group['lr'] = lr*group['multiplier']
        model.train(); order = torch.randperm(len(keys), generator=gen, device='cuda'); sums = {}
        for start in range(0, len(keys), 128):
            idx = order[start:start+128]; hidden = episode.hide(idx, episode_gen)
            loss, parts = student_loss(model, ctx, fit, keys, idx, episode, hidden)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True); opt.step()
            for k,v in parts.items(): sums[k] = sums.get(k, 0.)+len(idx)*float(v.detach())
        row = dict(epoch=epoch, lr=lr, **{k:v/len(keys) for k,v in sums.items()}); history.append(row)
        c.write(folder/'history.json', history)
        if epoch in (1,8,16,24,32): emit('STUDENT', dict(variant=variant, **row))
        if epoch in (16,32):
            dest = folder/f'epoch{epoch}'; dest.mkdir()
            torch.save(dict(state_dict=stage.cpu(model.state_dict()), seed=args.seed,
                graph=args.graph, epoch=epoch, optimizer=stage.cpu(opt.state_dict())), dest/'model.pt')
            predictions = predict(model, ctx, keys)
            for s in SPLITS: c.save(dest/(s+'.npz'), **predictions[s])
            result = dict(variant=variant, seed=args.seed, student_epoch=epoch,
                checkpoint_sha256=c.base.sha(dest/'model.pt'), teacher_keys_sha256=c.base.sha(args.out/'teacher/keys.npz'),
                input_hashes=ctx['hashes'], FIT_alignment=float(F.cosine_similarity(torch.as_tensor(predictions['fit']['student_query'], device='cuda'), keys).mean()),
                temperature=float(model.log_temperature.exp()), matrix_change_norm=float((model.matrix-model.eye).norm()),
                H_interaction_norm=float(model.core.metric.weight[:,64:].norm()),
                prediction_sha256={s:c.base.sha(dest/(s+'.npz')) for s in SPLITS})
            c.write(dest/'prediction_freeze.json', result)
            for s in ('tune','hold'):
                truth = c.load(args.out/'active/parent/labels'/(s+'.npz'))
                np.testing.assert_array_equal(truth['perts'], predictions[s]['perts'])
                result[s.upper()+'_PD'] = float(c.panel.pearson_delta(predictions[s]['gene_delta'], truth['gene_delta']))
            result['delta_HOLD'] = result['HOLD_PD']-.5895896176869082
            result['delta_TUNE'] = result['TUNE_PD']-.36634776242564815
            c.write(dest/'result.json', result)
            c.write(args.out/'results.json', [c.panel.read_json(p) for p in sorted((args.out/'arms').glob('*/epoch*/result.json'))])
            emit('RESULT', result)


def verify(args):
    ctx, fit, bags = load(args.out); model = FilmTeacher(bags)
    model.load_state_dict(torch.load(args.out/'teacher/teacher.pt', map_location='cuda', weights_only=True)['state_dict']); model.eval()
    keys = teacher_bank(model, fit)
    np.testing.assert_array_equal(keys.cpu().numpy(), c.load(args.out/'teacher/keys.npz')['keys'])
    del model; gc.collect(); torch.cuda.empty_cache()
    rows = c.panel.read_json(args.out/'results.json')
    for row in rows:
        folder = args.out/'arms'/f"{row['variant']}_s{row['seed']}"/f"epoch{row['student_epoch']}"
        assert c.base.sha(folder/'model.pt') == row['checkpoint_sha256']
        saved = torch.load(folder/'model.pt', map_location='cuda', weights_only=True)
        student = TransferStudent(args.out, saved['seed'], saved['graph']); student.load_state_dict(saved['state_dict'])
        pred = predict(student, ctx, keys)
        for s in SPLITS:
            assert c.base.sha(folder/(s+'.npz')) == row['prediction_sha256'][s]
            for k,v in c.load(folder/(s+'.npz')).items(): np.testing.assert_array_equal(v, pred[s][k])
        assert row['input_hashes'] == ctx['hashes']
    for record in c.panel.read_json(args.out/'source_receipts.json')['files']:
        assert c.base.sha(args.out/record['path']) == record['sha256']
    for name,digest in c.panel.read_json(args.out/'graph/manifest.json')['sha256'].items():
        assert c.base.sha(args.out/'graph'/name) == digest
    assert c.base.sha(args.out/'control_identity.npz') == CONTROL_SHA
    c.write(args.out/'runner_verification.json', dict(verified=True, teacher_keys_exact=True,
        prediction_replay_max_error=0., checkpoints_replayed=len(rows), all_upstream_hashes_unchanged=True))
    emit('VERIFIED', {'checkpoints':len(rows)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('prepare','preflight','teacher','arm','verify'))
    p.add_argument('--out', type=Path, required=True); p.add_argument('--graph', action='store_true')
    p.add_argument('--seed', type=int, default=SEED); args = p.parse_args()
    stage.t.s.a.b.guard(); c.base.seed_all(SEED); stage.d.PRESERVE_QUERY_CORE = True
    c.a.frozen.representations = stage.representations
    torch.backends.mha.set_fastpath_enabled(False)
    globals()[args.phase](args)


if __name__ == '__main__':
    main()
