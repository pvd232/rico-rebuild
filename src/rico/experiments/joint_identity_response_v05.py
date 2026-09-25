"""TUNE-only staged KNN/PPI-spectral response refinement experiment.

Reuses frozen basis, control, response, identity and scoring artifacts. No HOLD
response array is decoded or scored. Prior-only HOLD identities may seed graph
context by FIT retrieval, exactly as in the historical graph construction.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rico.domain.hopfield import HopfieldEncoder, configure_reproducible_torch
from rico.domain.joint_identity_response import (
    SOURCES, ResidualPriorIdentity, SpectralResponseRefiner,
    knn_response_seed, response_episode, unit_checks,
)
from rico.domain.response_targets import _ridge_predict
from rico.hashing import typed_array_sha256
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import load_prior_build

EXPERIMENT = Path('/home/machina/rico-controlstate-stopping-experiment')
ROOT = EXPERIMENT / 'family64_compact_retune' / 'r1e5_p0125'
PROD = Path('/home/machina/rico')
REGIMES = (
    ('adaptive_current', True, .055, .05, .40, .70),
    ('adaptive_moderate', True, .055, .04, .30, .70),
    ('fixed_035', False, .035, .05, .40, .70),
    ('fixed_055', False, .055, .05, .40, .70),
)
TOPKS = (400, 800, 1200, 1600)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def report(tag: str, value: object) -> None:
    print(tag, json.dumps(value, sort_keys=True), flush=True)


def correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aa = a - a.mean(1, keepdim=True)
    bb = b - b.mean(1, keepdim=True)
    return (aa * bb).sum(1) / (aa.norm(dim=1) * bb.norm(dim=1)).clamp_min(1e-8)


def normalized_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def retrieval_weights(similarity: torch.Tensor, topk: int, regime: tuple) -> torch.Tensor:
    _, adaptive, temperature, tmin, tmax, theta = regime
    selected = torch.topk(similarity, k=min(topk, similarity.shape[1]), dim=1)
    if adaptive:
        maximum = selected.values.max(1, keepdim=True).values
        tau = tmin + (tmax - tmin) * torch.sigmoid(25 * (theta - maximum))
    else:
        tau = temperature
    weights = F.softmax(selected.values / tau, dim=1)
    return torch.zeros_like(similarity).scatter(1, selected.indices, weights)


def load_data(device: torch.device, out: Path) -> dict:
    paths = {
        'descriptor': ROOT / 'cluster64_gnn.npz',
        'raw_descriptor': ROOT / 'cluster64.npz',
        'target': ROOT / 'response_target_bundle.npz',
        'target_metadata': ROOT / 'response_target_bundle.json',
        'control': ROOT / 'ctrl19_holdout.npz',
        'family': ROOT / 'family64.npz',
        'scoring': EXPERIMENT / 'strict_fit_only_1500' / 'global_control_scoring_truth.npz',
        'catalog': PROD / 'inputs/regenerated/gene_catalog.json',
        'gene_family': PROD / 'inputs/regenerated/priors/gene_family.npz',
        'ppi_spectral': PROD / 'inputs/regenerated/priors/ppi_spectral.npz',
        'grn_ppr_src': Path('/home/machina/rico-fullstack-controlstate-ablation/correct_0580_shared/grn_ppr_src.npz'),
        'corum': PROD / 'inputs/regenerated/priors/corum.npz',
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    receipt = {name: {'path': str(path), 'sha256': sha(path)} for name, path in paths.items()}
    write_json(out / 'input_manifest.json', receipt)
    tensor = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)
    with np.load(paths['descriptor'], allow_pickle=False) as z:
        features = {s: z['feature_' + s].copy() for s in ('fit', 'tune')}
        axes = {s: z['perts_' + s].astype(str) for s in ('fit', 'tune')}
    with np.load(paths['raw_descriptor'], allow_pickle=False) as z:
        raw_response_fit = z['feature_fit'][:, 64:128].copy()
        assert np.array_equal(raw_response_fit, features['fit'][:, 64:128])
    meta = json.loads(paths['target_metadata'].read_text())
    # Read only explicitly named FIT/TUNE arrays; no generic load-all helper.
    with np.load(paths['target'], allow_pickle=False) as z:
        target = {}
        for name in ('coefficient_targets_fit', 'matched_delta_fit', 'gene_shift_fit', 'gene_shift_tune'):
            target[name] = z[name].copy()
            assert typed_array_sha256(target[name]) == meta['training_array_sha256'][name]
        for s in ('fit', 'tune'):
            assert np.array_equal(z['perts_' + s].astype(str), axes[s])
    with np.load(paths['control'], allow_pickle=False) as z:
        control_fit = z['ctrl19_fit'].copy()
        control_tune = z['cluster_probability_tune'] @ z['cluster_decoder']
        for s in ('fit', 'tune'):
            assert np.array_equal(z['perts_' + s].astype(str), axes[s])
    shift = _ridge_predict(control_fit, target['gene_shift_fit'], control_tune, 0.1)
    with np.load(paths['scoring'], allow_pickle=False) as z:
        truth = z['global_delta_tune'].copy()
        if 'perts_tune' in z.files:
            assert np.array_equal(z['perts_tune'].astype(str), axes['tune'])
    with np.load(paths['family'], allow_pickle=False) as z:
        families = [z['family64_fit'].copy(), z['family64_tune'].copy(), z['family64_hold_proxy'].copy()]
        identifiers = [z['hgnc_ids_' + s].astype(str) for s in ('fit', 'tune', 'hold_proxy')]
        for s in ('fit', 'tune'):
            assert np.array_equal(z['perts_' + s].astype(str), axes[s])
    nf, nt = len(families[0]), len(families[1])
    all_ids = np.concatenate(identifiers)
    assert len(set(all_ids)) == len(all_ids)
    family_mean = families[0].mean(0, keepdims=True)
    family_std = np.maximum(families[0].std(0, keepdims=True), 1e-6)
    ridge = ((np.concatenate(families) - family_mean) / family_std).astype(np.float32)
    catalog = load_gene_catalog(paths['catalog'])
    mapping = {g.hgnc_id: i for i, g in enumerate(catalog.genes)}
    rows = np.asarray([mapping[x] for x in all_ids], dtype=np.int64)
    views, widths, normalization = {}, {}, {}
    ppi_matrix = None
    for source in SOURCES:
        prior = load_prior_build(paths[source], catalog=catalog)
        x = np.asarray(prior.matrix, dtype=np.float32)
        mean = x[rows[:nf]].mean(0, keepdims=True)
        std = np.maximum(x[rows[:nf]].std(0, keepdims=True), 1e-6)
        selected = np.nan_to_num((x[rows] - mean) / std).astype(np.float32)
        if not np.isfinite(selected).all():
            raise ValueError('nonfinite prior ' + source)
        views[source] = tensor(selected)
        widths[source] = x.shape[1]
        normalization[source + '_mean'] = mean
        normalization[source + '_std'] = std
        if source == 'ppi_spectral':
            ppi_matrix = x.copy()
    assert ppi_matrix is not None
    n = len(catalog.genes)
    # The historical graph is PPI-SPECTRAL similarity, not direct binary PPI edges.
    pnorm = ppi_matrix / np.maximum(np.linalg.norm(ppi_matrix, axis=1, keepdims=True), 1e-12)
    neighbors = np.empty((n, 4), dtype=np.int64)
    weights = np.empty((n, 4), dtype=np.float32)
    for start in range(0, n, 512):
        end = min(start + 512, n)
        similarity = pnorm[start:end] @ pnorm.T
        similarity[np.arange(end - start), np.arange(start, end)] = -np.inf
        selected = np.argpartition(-similarity, kth=3, axis=1)[:, :4]
        score = np.maximum(np.take_along_axis(similarity, selected, axis=1), 0) ** .35
        score /= np.maximum(score.sum(1, keepdims=True), 1e-8)
        neighbors[start:end], weights[start:end] = selected, score
    np.savez_compressed(out / 'frozen_graph_and_normalization.npz',
        neighbors=neighbors, weights=weights, node_rows=rows, perturbation_ids=all_ids,
        ridge_identity=ridge, family_mean=family_mean, family_std=family_std, **normalization)
    data = dict(nf=nf, nt=nt, n=n, ids=all_ids, device=device,
        features={s: tensor(v) for s, v in features.items()},
        response=tensor(raw_response_fit), coefficient=tensor(target['coefficient_targets_fit']),
        values=tensor(target['matched_delta_fit']), shift=tensor(shift), truth=tensor(truth),
        ridge=tensor(ridge), ridge_numpy=ridge, views=views, widths=widths,
        node_rows=torch.as_tensor(rows, device=device),
        neighbors=torch.as_tensor(neighbors, device=device), weights=tensor(weights),
        support=torch.arange(nf, device=device), manifest=receipt)
    report('V05_INPUTS', dict(fit=nf, tune=nt, hold_prior_only=len(families[2]), graph_nodes=n,
        graph_edges=n * 4, widths=widths, hold_response_arrays_read=0, shift_penalty=.1))
    return data


@torch.no_grad()
def evaluate(adapter: nn.Module, fit: torch.Tensor, tune: torch.Tensor, data: dict) -> tuple[dict, list]:
    adapter.eval()
    similarity = adapter(tune) @ adapter(fit).T
    search = []
    for topk in TOPKS:
        for regime in REGIMES:
            weights = retrieval_weights(similarity, topk, regime)
            score = float(correlation(weights @ data['values'] + data['shift'], data['truth']).mean().cpu())
            search.append(dict(topk=topk, regime=regime[0], tune_pd=score))
    best = max(search, key=lambda x: x['tune_pd'])
    return best.copy(), search


def episode(data: dict, identity: torch.Tensor, support: torch.Tensor,
            graph: SpectralResponseRefiner | None, steps: int = 2,
            response: torch.Tensor | None = None) -> torch.Tensor:
    return response_episode(identity, data['response'] if response is None else response,
        support, data['node_rows'], data['neighbors'], data['weights'], graph, steps=steps)


def assemble(data: dict, response: torch.Tensor, identity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nf, nt = data['nf'], data['nt']
    # Preserve the historical adapter's fixed input scales and offsets exactly.
    def block(s: str, indices: slice) -> torch.Tensor:
        old = data['features'][s]
        family = old[:, 128:] + 1.4 * (identity[indices] - data['ridge'][indices])
        return torch.cat((old[:, :64], response[indices], family), dim=1)
    return block('fit', slice(0, nf)), block('tune', slice(nf, nf + nt))


def teacher_distribution(coefficient: torch.Tensor) -> torch.Tensor:
    normalized = F.normalize(coefficient - coefficient.mean(1, keepdim=True), dim=1)
    similarity = normalized @ normalized.T
    similarity.fill_diagonal_(-1e9)
    top = torch.topk(similarity, k=min(1600, len(coefficient) - 1), dim=1)
    return torch.zeros_like(similarity).scatter(1, top.indices, F.softmax(top.values / .043, dim=1)).detach()


def train_baseline(data: dict, seed: int, out: Path) -> tuple[nn.Module, dict]:
    configure_reproducible_torch(seed, data['device'], fast_cuda=True)
    adapter = HopfieldEncoder(192, 384, 128).to(data['device'])
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=2e-4, weight_decay=1e-3, fused=True)
    target = teacher_distribution(data['coefficient'])
    best, state, history = None, None, []
    fit, tune = data['features']['fit'], data['features']['tune']
    for epoch in range(1, 91):
        adapter.train()
        key = adapter(fit)
        logits = key @ key.T / .041
        logits.fill_diagonal_(-1e9)
        loss = F.kl_div(F.log_softmax(logits, dim=1), target, reduction='batchmean')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 5)
        optimizer.step()
        if epoch == 1 or epoch % 10 == 0:
            score, search = evaluate(adapter, fit, tune, data)
            score['epoch'] = epoch
            history.append(dict(epoch=epoch, loss=float(loss.detach().cpu()), best=score, search=search))
            if best is None or score['tune_pd'] > best['tune_pd']:
                best, state = score, copy.deepcopy(adapter.state_dict())
    assert state is not None and best is not None
    adapter.load_state_dict(state)
    if seed == 123457 and abs(best['tune_pd'] - .3383180797100067) > 2e-5:
        write_json(out / 'baseline_parity_failure.json', dict(best=best, history=history))
        raise RuntimeError('canonical baseline parity failed; stopping before architectural comparisons')
    torch.save(dict(adapter=state, best=best, seed=seed), out / 'baseline.pt')
    row = dict(name='accepted_frozen_baseline', seed=seed, best=best, history=history)
    write_json(out / 'baseline.json', row)
    report('V05_BASELINE', {k:v for k,v in row.items() if k != 'history'})
    return adapter, row


def graph_stage(data: dict, adapter: nn.Module, seed: int, out: Path) -> tuple[nn.Module, list]:
    configure_reproducible_torch(seed, data['device'], fast_cuda=True)
    ridge, support = data['ridge'], data['support']
    graph = SpectralResponseRefiner().to(data['device'])
    rows = []
    with torch.no_grad():
        for name, operator, steps in (
            ('ridge_knn_only', None, 1), ('ridge_knn_fixed_spectral_1step', graph, 1),
            ('ridge_knn_fixed_spectral_2step', graph, 2),
        ):
            predicted = episode(data, ridge, support, operator, steps)
            fit, tune = assemble(data, predicted, ridge)
            best, search = evaluate(adapter, fit, tune, data)
            row = dict(name=name, seed=seed, best=best, search=search)
            rows.append(row)
            report('V05_GRAPH_CONTROL', {k:v for k,v in row.items() if k != 'search'})
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(graph.parameters(), lr=2e-3, weight_decay=1e-4)
    best, best_state, history = None, None, []
    for epoch in range(301):
        if epoch > 0:
            hidden_np = rng.choice(data['nf'], max(64, data['nf'] // 5), replace=False)
            hidden = torch.as_tensor(hidden_np, device=data['device'])
            allowed = torch.ones(data['nf'], dtype=torch.bool, device=data['device'])
            allowed[hidden] = False
            support = data['support'][allowed]
            prediction = episode(data, ridge, support, graph)[hidden]
            truth = data['response'][hidden]
            loss = F.mse_loss(prediction, truth) + .05 * (1 - correlation(prediction, truth).mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(graph.parameters(), 5)
            optimizer.step()
        if epoch % 50 == 0:
            with torch.no_grad():
                predicted = episode(data, ridge, data['support'], graph)
                fit, tune = assemble(data, predicted, ridge)
                score, search = evaluate(adapter, fit, tune, data)
                score['epoch'] = epoch
                history.append(dict(epoch=epoch, best=score, search=search))
                if best is None or score['tune_pd'] > best['tune_pd']:
                    best, best_state = score, copy.deepcopy(graph.state_dict())
    graph.load_state_dict(best_state)
    torch.save(dict(graph=best_state, best=best, seed=seed), out / 'graph.pt')
    rows.append(dict(name='ridge_knn_learned_spectral_2step', seed=seed, best=best, history=history))
    write_json(out / 'graph.json', rows)
    report('V05_GRAPH_LEARNED', dict(seed=seed, best=best))
    return graph, rows


def data_checks(data: dict) -> dict:
    nf = data['nf']
    hidden = data['support'][::5]
    allowed = torch.ones(nf, dtype=torch.bool, device=data['device'])
    allowed[hidden] = False
    support = data['support'][allowed]
    graph = SpectralResponseRefiner().to(data['device'])
    with torch.no_grad():
        a = episode(data, data['ridge'], support, graph)
        poison = data['response'].clone()
        poison[hidden] += 10000
        b = episode(data, data['ridge'], support, graph, response=poison)
        assert torch.equal(a, b)
        # Numerical parity against the historical numpy KNN implementation.
        normalized = normalized_rows(data['ridge_numpy'])
        sim = normalized[nf:] @ normalized[:nf].T
        indices = np.argpartition(-sim, kth=15, axis=1)[:, :16]
        logits = np.take_along_axis(sim, indices, axis=1) / .18
        logits -= logits.max(1, keepdims=True)
        weights = np.exp(logits); weights /= weights.sum(1, keepdims=True)
        reference = np.einsum('nk,nkd->nd', weights, data['response'].cpu().numpy()[indices])
        rebuilt = knn_response_seed(data['ridge'], data['response'], data['support'])[nf:].cpu().numpy()
        error = float(np.sqrt(np.mean((reference - rebuilt) ** 2)))
        # Tiny kernel differences can change near-tied top-k membership; log rather than conceal them.
        if error > 1e-3:
            raise RuntimeError(f'numpy/torch KNN parity failed: RMSE={error}')
    checks = dict(actual_data_masked_label_poison_max_error=0.0, numpy_torch_knn_rmse=error,
                  hold_response_arrays_read=0, frozen_basis_reused=True)
    report('V05_DATA_CHECKS', checks)
    return checks


def joint_stage(data: dict, baseline: nn.Module, graph_init: nn.Module,
                seed: int, out: Path) -> list:
    rows = []
    nf = data['nf']
    normalized_coeff = F.normalize(data['coefficient'] - data['coefficient'].mean(1, keepdim=True), dim=1)
    coefficient_scale = data['coefficient'].var(dim=0, correction=0).mean().clamp_min(1e-8)
    for objective in ('kl', 'reconstruction'):
        for learned in (False, True):
            configure_reproducible_torch(seed, data['device'], fast_cuda=True)
            adapter = copy.deepcopy(baseline)
            graph = copy.deepcopy(graph_init)
            identity_model = ResidualPriorIdentity(data['widths']).to(data['device']) if learned else None
            parameters = list(adapter.parameters()) + list(graph.parameters())
            if identity_model is not None:
                parameters += list(identity_model.parameters())
            optimizer = torch.optim.AdamW(parameters, lr=2e-4, weight_decay=1e-3, fused=True)
            rng = np.random.default_rng(seed)
            best, best_state, history = None, None, []
            name = ('joint_residual_identity_' if learned else 'joint_fixed_ridge_') + objective
            for epoch in range(91):
                identity = identity_model(data['views'], data['ridge']) if learned else data['ridge']
                if epoch > 0:
                    hidden = torch.as_tensor(rng.choice(nf, max(64, nf // 5), replace=False), device=data['device'])
                    allowed = torch.ones(nf, dtype=torch.bool, device=data['device'])
                    allowed[hidden] = False
                    support = data['support'][allowed]
                    predicted = episode(data, identity, support, graph)
                    query_features, _ = assemble(data, predicted, identity)
                    # Memory keys have their observed FIT Response64, not graph-predicted labels.
                    key_features = torch.cat((data['features']['fit'][support, :128],
                        data['features']['fit'][support, 128:] + 1.4 * (identity[support] - data['ridge'][support])), dim=1)
                    logits = adapter(query_features[hidden]) @ adapter(key_features).T / .041
                    if objective == 'kl':
                        target = F.softmax((normalized_coeff[hidden] @ normalized_coeff[support].T) / .043, dim=1)
                        loss = F.kl_div(F.log_softmax(logits, dim=1), target, reduction='batchmean')
                    else:
                        reconstruction = F.softmax(logits, dim=1) @ data['coefficient'][support]
                        truth = data['coefficient'][hidden]
                        loss = F.mse_loss(reconstruction, truth) / coefficient_scale + .05 * (1 - correlation(reconstruction, truth).mean())
                    if learned:
                        loss = loss + .01 * (identity - data['ridge']).square().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, 5)
                    optimizer.step()
                if epoch == 0 or epoch == 1 or epoch % 10 == 0:
                    with torch.no_grad():
                        identity = identity_model(data['views'], data['ridge']) if learned else data['ridge']
                        predicted = episode(data, identity, data['support'], graph)
                        fit, tune = assemble(data, predicted, identity)
                        score, search = evaluate(adapter, fit, tune, data)
                        score['epoch'] = epoch
                        drift = float((identity - data['ridge']).square().mean().sqrt().cpu())
                        history.append(dict(epoch=epoch, best=score, search=search, identity_rms_drift=drift))
                        if best is None or score['tune_pd'] > best['tune_pd']:
                            best = score
                            best_state = dict(adapter=copy.deepcopy(adapter.state_dict()),
                                graph=copy.deepcopy(graph.state_dict()),
                                identity=copy.deepcopy(identity_model.state_dict()) if learned else None,
                                identity_rms_drift=drift)
            adapter.load_state_dict(best_state['adapter']); graph.load_state_dict(best_state['graph'])
            if learned:
                identity_model.load_state_dict(best_state['identity'])
            with torch.no_grad():
                identity = identity_model(data['views'], data['ridge']) if learned else data['ridge']
                predicted = episode(data, identity, data['support'], graph)
                fit, tune = assemble(data, predicted, identity)
                replay, _ = evaluate(adapter, fit, tune, data)
                assert abs(replay['tune_pd'] - best['tune_pd']) < 1e-7
            torch.save(dict(**best_state, best=best, seed=seed, objective=objective), out / (name + '.pt'))
            np.savez_compressed(out / (name + '_identity_and_response.npz'),
                perturbation_ids=data['ids'], identity=identity.cpu().numpy(),
                response64=predicted.cpu().numpy())
            row = dict(name=name, seed=seed, best=best, objective=objective,
                identity_rms_drift=best_state['identity_rms_drift'], replay_passed=True, history=history)
            write_json(out / (name + '.json'), row)
            report('V05_JOINT', {k:v for k,v in row.items() if k != 'history'})
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[123457, 123458, 123459])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    device = torch.device('cuda')
    checks = unit_checks(device)
    report('V05_UNIT_CHECKS', checks)
    data = load_data(device, args.output)
    checks.update(data_checks(data))
    write_json(args.output / 'checks.json', checks)
    spec = dict(study='joint_identity_response_v05', seeds=args.seeds,
        baseline_epochs=90, graph_epochs=300, joint_epochs=90, pseudo_hold_fraction=.2,
        graph=dict(source='ppi_spectral_cosine', neighbors=4, power=.35, steps=2, initial_alpha=.38),
        knn=dict(k=16, temperature=.18, membership_gradient=False),
        objectives=['kl', 'normalized_coefficient_mse_plus_0.05_correlation'],
        identity_residual_penalty=.01, selection='TUNE only; HOLD not decoded or scored',
        frozen=['control model', 'response basis', 'response labels', 'shift model', 'graph topology'],
        caveat='Episode exclusion applies to response-memory paths, not refitting frozen supervised ridge/control/basis artifacts per mask.',
        spec_source='Biologically_Grounded_Graph_Encoder_Design_Specification_v0.5.md Addendum A; separate response-module extension',
        repository_commit=os.environ.get('GITHUB_SHA'), run_id=os.environ.get('GITHUB_RUN_ID'))
    write_json(args.output / 'experiment_spec.json', spec)
    all_rows = []
    for seed in args.seeds:
        out = args.output / str(seed)
        out.mkdir(exist_ok=True)
        baseline, base_row = train_baseline(data, seed, out)
        graph, graph_rows = graph_stage(data, baseline, seed, out)
        joint_rows = joint_stage(data, baseline, graph, seed, out)
        all_rows.extend([base_row] + graph_rows + joint_rows)
        write_json(args.output / 'partial_results.json', all_rows)
    aggregate = []
    for name in sorted({r['name'] for r in all_rows}):
        values = [r['best']['tune_pd'] for r in all_rows if r['name'] == name]
        aggregate.append(dict(name=name, tune_mean=float(np.mean(values)),
            tune_std=float(np.std(values)), per_seed=values))
    aggregate.sort(key=lambda r: r['tune_mean'], reverse=True)
    summary = dict(aggregate=aggregate, results=all_rows, checks=checks,
        hold_evaluated=False, elapsed_seconds=time.time() - started,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), specification=spec)
    write_json(args.output / 'summary.json', summary)
    outputs = {str(p.relative_to(args.output)): sha(p) for p in args.output.rglob('*') if p.is_file()}
    receipt = dict(status='completed', repository_commit=os.environ.get('GITHUB_SHA'),
        run_id=os.environ.get('GITHUB_RUN_ID'), script_sha256=sha(Path(__file__)),
        module_sha256=sha(Path(__file__).parents[1] / 'domain/joint_identity_response.py'),
        inputs=data['manifest'], outputs=outputs, started_unix=started, finished_unix=time.time(),
        python=platform.python_version(), torch=torch.__version__, device=torch.cuda.get_device_name(0))
    write_json(args.output / 'resolved_artifact_spec.json', receipt)
    report('V05_FINAL', {k:v for k,v in summary.items() if k != 'results'})


if __name__ == '__main__':
    main()
