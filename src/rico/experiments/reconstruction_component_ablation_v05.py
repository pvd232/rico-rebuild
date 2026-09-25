"""Two-by-two reconstruction trainability ablation; ridge identity stays fixed.

Source checkpoints and all frozen data are reused from run 36080426527. The
joint arm must replay the previous result before any attribution is reported.
Graph-only training differentiates THROUGH the frozen adapter, not its weights.
HOLD response arrays are never decoded or scored. This is a standalone
experiment with explicit receipts, not a registered native Viper stage.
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
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rico.domain.hopfield import HopfieldEncoder, configure_reproducible_torch
from rico.domain.joint_identity_response import SpectralResponseRefiner, unit_checks
from rico.experiments import joint_identity_response_v05 as previous
from rico.experiments.joint_identity_response_v05 import (
    REGIMES, assemble, correlation, data_checks, episode, evaluate,
    load_data, report, retrieval_weights, sha, write_json,
)

SOURCE = Path('/home/machina/rico-controlstate-stopping-experiment/knn_ppi_joint_identity_v05/36080426527')
SEEDS = (123457, 123458, 123459)
ARMS = {
    'frozen_warm_start': (False, False),
    'adapter_only': (True, False),
    'graph_only': (False, True),
    'joint': (True, True),
}
CHECKPOINT_EPOCHS = (0, 1, 10, 20, 30, 40, 50, 60, 70, 80, 90)


def cpu_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def tensor_digest(value: torch.Tensor) -> str:
    a = value.detach().cpu().contiguous().numpy()
    h = hashlib.sha256(str(a.dtype).encode() + repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def state_digest(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode()); h.update(tensor_digest(state[name]).encode())
    return h.hexdigest()


def state_difference(a: dict, b: dict) -> dict:
    if set(a) != set(b):
        raise ValueError('state keys differ')
    squares, count, maximum = 0.0, 0, 0.0
    for name in a:
        d = a[name].detach().cpu().double() - b[name].detach().cpu().double()
        squares += float(d.square().sum()); count += d.numel()
        maximum = max(maximum, float(d.abs().max()))
    return {'rms': (squares / max(count, 1)) ** .5, 'max_abs': maximum,
            'exact': all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)}


def frozen_data_digests(data: dict) -> dict[str, str]:
    keys = ('response', 'coefficient', 'values', 'shift', 'truth', 'ridge',
            'support', 'node_rows', 'neighbors', 'weights')
    result = {key: tensor_digest(data[key]) for key in keys}
    for group in ('features', 'views'):
        result.update({group + '/' + key: tensor_digest(value) for key, value in data[group].items()})
    return result


def code_digests() -> dict[str, str]:
    return {str(path): sha(path) for path in (
        Path(__file__), Path(previous.__file__),
        Path(__file__).parents[1] / 'domain/joint_identity_response.py',
    )}


def validate_source(source: Path) -> dict:
    receipt = json.loads((source / 'resolved_artifact_spec.json').read_text())
    if receipt['run_id'] != '36080426527':
        raise ValueError('unexpected source study')
    checked = 0
    for relative, digest in receipt['outputs'].items():
        if relative == 'execution.log':
            continue  # Previous independent verification binds this completed log.
        if sha(source / relative) != digest:
            raise RuntimeError('changed source output: ' + relative)
        checked += 1
    for item in receipt['inputs'].values():
        if sha(Path(item['path'])) != item['sha256']:
            raise RuntimeError('changed input: ' + item['path'])
    if sha(Path(previous.__file__)) != receipt['script_sha256']:
        raise RuntimeError('source experiment helper code changed')
    domain = Path(__file__).parents[1] / 'domain/joint_identity_response.py'
    if sha(domain) != receipt['module_sha256']:
        raise RuntimeError('source graph/identity domain code changed')
    return dict(receipt_sha256=sha(source / 'resolved_artifact_spec.json'),
                checked_source_outputs=checked, checked_inputs=len(receipt['inputs']),
                source_inputs=receipt['inputs'])


def confirm_data_replay(data: dict, out: Path, source: Path) -> None:
    with np.load(source / 'frozen_graph_and_normalization.npz', allow_pickle=False) as a, \
         np.load(out / 'frozen_graph_and_normalization.npz', allow_pickle=False) as b:
        if a.files != b.files or any(not np.array_equal(a[key], b[key]) for key in a.files):
            raise RuntimeError('frozen graph or normalization changed')
    if (data['nf'], data['nt']) != (1427, 357):
        raise RuntimeError('unexpected split size')


def load_warm_start(source: Path, seed: int, device: torch.device) -> tuple:
    base = torch.load(source / str(seed) / 'baseline.pt', map_location=device, weights_only=False)
    graph_payload = torch.load(source / str(seed) / 'graph.pt', map_location=device, weights_only=False)
    adapter = HopfieldEncoder(192, 384, 128).to(device)
    graph = SpectralResponseRefiner().to(device)
    adapter.load_state_dict(base['adapter']); graph.load_state_dict(graph_payload['graph'])
    return adapter, graph, base, graph_payload


@torch.no_grad()
def score_vector(adapter: nn.Module, fit: torch.Tensor, tune: torch.Tensor,
                 data: dict, selected: dict) -> np.ndarray:
    adapter.eval()
    regime = next(r for r in REGIMES if r[0] == selected['regime'])
    weights = retrieval_weights(adapter(tune) @ adapter(fit).T, selected['topk'], regime)
    return correlation(weights @ data['values'] + data['shift'], data['truth']).cpu().numpy()


@torch.no_grad()
def snapshot(adapter: nn.Module, graph: nn.Module, data: dict,
             epoch: int, policy: dict) -> tuple[dict, list]:
    predicted = episode(data, data['ridge'], data['support'], graph)
    fit, tune = assemble(data, predicted, data['ridge'])
    best, search = evaluate(adapter, fit, tune, data)
    best['epoch'] = epoch
    fixed_score = float(score_vector(adapter, fit, tune, data, policy).mean())
    return dict(epoch=epoch, best=best, fixed_policy_tune_pd=fixed_score), search


def gradient_norm(parameters: list[nn.Parameter]) -> float:
    return sum(float(p.grad.detach().double().square().sum().cpu())
               for p in parameters if p.grad is not None) ** .5


def train_arm(data: dict, baseline: nn.Module, initial_graph: nn.Module,
              source: Path, seed: int, name: str, out: Path, policy: dict) -> dict:
    configure_reproducible_torch(seed, data['device'], fast_cuda=True)
    adapter, graph = copy.deepcopy(baseline), copy.deepcopy(initial_graph)
    train_adapter, train_graph = ARMS[name]
    adapter.requires_grad_(train_adapter); graph.requires_grad_(train_graph)
    initial_a, initial_g = cpu_state(adapter), cpu_state(graph)
    ap, gp = list(adapter.parameters()), list(graph.parameters())
    parameters = ([*ap] if train_adapter else []) + ([*gp] if train_graph else [])
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, weight_decay=1e-3, fused=True) if parameters else None
    rng = np.random.default_rng(seed)
    mask_hash = hashlib.sha256()
    coefficient_scale = data['coefficient'].var(dim=0, correction=0).mean().clamp_min(1e-8)
    history, losses, best, best_state = [], [], None, None
    max_grad_a = max_grad_g = 0.0
    clipped = 0
    for epoch in range(91 if parameters else 1):
        if epoch:
            hidden_np = rng.choice(data['nf'], max(64, data['nf'] // 5), replace=False)
            mask_hash.update(hidden_np.astype('<i8').tobytes())
            hidden = torch.as_tensor(hidden_np, device=data['device'])
            allowed = torch.ones(data['nf'], dtype=torch.bool, device=data['device'])
            allowed[hidden] = False
            support = data['support'][allowed]
            identity = data['ridge']
            predicted = episode(data, identity, support, graph)
            query_features, _ = assemble(data, predicted, identity)
            # Keep the exact source arithmetic, including the zero ridge delta.
            key_features = torch.cat((data['features']['fit'][support, :128],
                data['features']['fit'][support, 128:] + 1.4 * (identity[support] - data['ridge'][support])), dim=1)
            # No no_grad here: graph-only needs input gradients through the frozen adapter.
            logits = adapter(query_features[hidden]) @ adapter(key_features).T / .041
            reconstruction = F.softmax(logits, dim=1) @ data['coefficient'][support]
            truth = data['coefficient'][hidden]
            loss = F.mse_loss(reconstruction, truth) / coefficient_scale + .05 * (1 - correlation(reconstruction, truth).mean())
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite reconstruction loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            ga, gg = gradient_norm(ap), gradient_norm(gp)
            if not train_adapter and any(p.grad is not None for p in ap):
                raise RuntimeError('frozen adapter received parameter gradients')
            if not train_graph and any(p.grad is not None for p in gp):
                raise RuntimeError('frozen graph received parameter gradients')
            max_grad_a, max_grad_g = max(max_grad_a, ga), max(max_grad_g, gg)
            total = float(torch.nn.utils.clip_grad_norm_(parameters, 5).cpu())
            if not np.isfinite(total):
                raise RuntimeError('nonfinite gradients')
            clipped += int(total > 5)
            optimizer.step()
            losses.append(dict(epoch=epoch, loss=float(loss.detach().cpu()),
                               adapter_gradient=ga, graph_gradient=gg, preclip_norm=total))
        if epoch in CHECKPOINT_EPOCHS:
            row, search = snapshot(adapter, graph, data, epoch, policy)
            row['search'] = search
            history.append(row)
            if best is None or row['best']['tune_pd'] > best['tune_pd']:
                best = row['best'].copy()
                best_state = dict(adapter=cpu_state(adapter), graph=cpu_state(graph))
    final_a, final_g = cpu_state(adapter), cpu_state(graph)
    da, dg = state_difference(final_a, initial_a), state_difference(final_g, initial_g)
    if (not train_adapter and not da['exact']) or (not train_graph and not dg['exact']):
        raise RuntimeError('a frozen component changed')
    if (train_adapter and (max_grad_a == 0 or da['exact'])) or (train_graph and (max_grad_g == 0 or dg['exact'])):
        raise RuntimeError('requested trainable component did not update')
    adapter.load_state_dict(best_state['adapter']); graph.load_state_dict(best_state['graph'])
    with torch.no_grad():
        predicted = episode(data, data['ridge'], data['support'], graph)
        fit, tune = assemble(data, predicted, data['ridge'])
        vector = score_vector(adapter, fit, tune, data, best)
        fixed_vector = score_vector(adapter, fit, tune, data, policy)
    if abs(float(vector.mean()) - best['tune_pd']) > 1e-7:
        raise RuntimeError('selected-checkpoint direct replay failed')
    parity = None
    if name == 'joint':
        old = torch.load(source / str(seed) / 'joint_fixed_ridge_reconstruction.pt', map_location='cpu', weights_only=False)
        parity = dict(score_difference=best['tune_pd'] - old['best']['tune_pd'],
                      adapter=state_difference(best_state['adapter'], old['adapter']),
                      graph=state_difference(best_state['graph'], old['graph']))
        if abs(parity['score_difference']) > 1e-7 or any(best[k] != old['best'][k] for k in ('epoch', 'topk', 'regime')):
            raise RuntimeError('joint comparator does not reproduce previous selected result')
        if max(parity['adapter']['max_abs'], parity['graph']['max_abs']) > 1e-6:
            raise RuntimeError('joint comparator weights do not reproduce previous result')
    checks = dict(adapter_final_change=da, graph_final_change=dg,
                  adapter_selected_change=state_difference(best_state['adapter'], initial_a),
                  graph_selected_change=state_difference(best_state['graph'], initial_g),
                  max_adapter_gradient=max_grad_a, max_graph_gradient=max_grad_g,
                  clipped_updates=clipped, frozen_components_exact=True,
                  ridge_identity_sha256=tensor_digest(data['ridge']))
    payload = dict(**best_state, seed=seed, name=name, best=best, fixed_policy=policy,
                   train_adapter=train_adapter, train_graph=train_graph,
                   initial_adapter_sha256=state_digest(initial_a), initial_graph_sha256=state_digest(initial_g))
    torch.save(payload, out / (name + '.pt'))
    np.savez_compressed(out / (name + '_arrays.npz'), tune_scores=vector,
        fixed_policy_tune_scores=fixed_vector, response64=predicted.cpu().numpy(), perturbation_ids=data['ids'])
    result = dict(name=name, seed=seed, best=best, fixed_policy=policy,
        fixed_policy_tune_pd_at_selected_checkpoint=float(fixed_vector.mean()),
        mask_sha256=mask_hash.hexdigest() if parameters else None,
        checks=checks, previous_joint_parity=parity, history=history, losses=losses)
    write_json(out / (name + '.json'), result)
    report('COMPONENT_ARM', {k:v for k,v in result.items() if k not in ('history', 'losses')})
    return result


def compare_results(rows: list[dict], out: Path) -> tuple[list, list]:
    aggregate, vectors, fixed_vectors = [], {}, {}
    for name in ('accepted_frozen_baseline', *ARMS):
        subset = [r for r in rows if r['name'] == name]
        values = [r['best']['tune_pd'] for r in subset]
        aggregate.append(dict(name=name, tune_mean=float(np.mean(values)),
            tune_seed_std=float(np.std(values)), per_seed=values,
            epochs=[r['best'].get('epoch') for r in subset]))
        for row in subset:
            with np.load(out / str(row['seed']) / (name + '_arrays.npz'), allow_pickle=False) as z:
                vectors.setdefault(name, []).append(z['tune_scores'].copy())
                fixed_vectors.setdefault(name, []).append(z['fixed_policy_tune_scores'].copy())
    rng = np.random.default_rng(718)
    indices = rng.integers(0, 357, size=(5000, 357))
    comparisons = []
    for a, b in (('adapter_only', 'frozen_warm_start'), ('graph_only', 'frozen_warm_start'),
                 ('joint', 'frozen_warm_start'), ('joint', 'adapter_only'),
                 ('joint', 'graph_only'), ('adapter_only', 'accepted_frozen_baseline')):
        x, y = np.stack(vectors[a]), np.stack(vectors[b])
        delta = (x - y).mean(0)
        fd = (np.stack(fixed_vectors[a]) - np.stack(fixed_vectors[b])).mean(0)
        comparisons.append(dict(a=a, b=b, mean_delta=float(delta.mean()),
            per_seed_delta=(x-y).mean(1).tolist(),
            conditional_95pct=np.quantile(delta[indices].mean(1), [.025,.975]).tolist(),
            fixed_warm_inference_policy_delta=float(fd.mean()),
            caveat='TUNE-only, conditional on selected checkpoints; not selection-adjusted or independent HOLD evidence.'))
    interaction = np.stack(vectors['joint']).mean(0) - np.stack(vectors['adapter_only']).mean(0) - np.stack(vectors['graph_only']).mean(0) + np.stack(vectors['frozen_warm_start']).mean(0)
    comparisons.append(dict(name='selected_score_factorial_interaction', mean_delta=float(interaction.mean()),
        caveat='Descriptive contrast of independently selected checkpoints, not a fixed-epoch causal interaction estimate.'))
    return aggregate, comparisons


def train(source: Path, out: Path) -> None:
    if (out / 'summary.json').exists():
        raise FileExistsError('refusing to overwrite completed experiment')
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    provenance = validate_source(source)
    device = torch.device('cuda')
    checks = unit_checks(device)
    data = load_data(device, out)
    confirm_data_replay(data, out, source)
    checks.update(data_checks(data))
    before = frozen_data_digests(data)
    plan = dict(study='reconstruction_component_ablation_v05', source_run='36080426527',
        source=str(source), seeds=list(SEEDS), arms=ARMS, checkpoint_epochs=CHECKPOINT_EPOCHS,
        optimizer=dict(name='AdamW', lr=2e-4, weight_decay=1e-3, fused=True, gradient_clip=5),
        loss='coefficient MSE divided by FIT mean coordinate variance + 0.05*(1-row correlation)',
        updates=90, episode_hidden_fraction=.2, training_temperature=.041,
        only_difference='which of adapter and response graph parameters may update',
        fixed=['ridge identity', 'KNN membership and scores from ridge', 'graph topology',
               'control model', 'response basis and labels', 'gene values', 'shift model'],
        selection='Inherited TUNE checkpoint and inference grid; HOLD not decoded or scored',
        qualification='Masks exclude response-memory paths; frozen supervised upstream artifacts are not refitted inside episodes.',
        spec_source='Biologically_Grounded_Graph_Encoder_Design_Specification_v0.5.md Addendum A',
        source_spec_sha256='51a18fe7b5f5a3baa484b2fb1e8620acb2ce6ca3576bd3c3c352e012b7af2ec2',
        repository_commit=os.environ.get('GITHUB_SHA'), run_id=os.environ.get('GITHUB_RUN_ID'))
    write_json(out / 'experiment_spec.json', plan)
    rows = []
    for seed in SEEDS:
        configure_reproducible_torch(seed, device, fast_cuda=True)
        folder = out / str(seed); folder.mkdir(exist_ok=True)
        adapter, graph, base, graph_payload = load_warm_start(source, seed, device)
        original = score_vector(adapter, data['features']['fit'], data['features']['tune'], data, base['best'])
        if abs(float(original.mean())-base['best']['tune_pd']) > 1e-7:
            raise RuntimeError('accepted baseline replay failed')
        policy = graph_payload['best']
        row = dict(name='accepted_frozen_baseline', seed=seed, best=base['best'])
        rows.append(row)
        original_fixed = score_vector(adapter, data['features']['fit'], data['features']['tune'], data, policy)
        np.savez_compressed(folder / 'accepted_frozen_baseline_arrays.npz',
                            tune_scores=original, fixed_policy_tune_scores=original_fixed)
        for name in ARMS:
            rows.append(train_arm(data, adapter, graph, source, seed, name, folder, policy))
        paired = [r for r in rows if r['seed'] == seed and r.get('mask_sha256')]
        if len({r['mask_sha256'] for r in paired}) != 1:
            raise RuntimeError('episode sampling differs across arms')
        write_json(out / 'partial_results.json', rows)
    if frozen_data_digests(data) != before:
        raise RuntimeError('frozen data mutated')
    checks.update(frozen_data_exact=True, episode_masks_identical=True, source_graph_arrays_exact=True,
                  previous_joint_reproduced_all_seeds=True, hold_response_arrays_read=0)
    aggregate, comparisons = compare_results(rows, out)
    summary = dict(aggregate=aggregate, comparisons=comparisons, results=rows, checks=checks,
                   elapsed_seconds=time.time()-started, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                   hold_evaluated=False, specification=plan)
    write_json(out / 'summary.json', summary)
    write_json(out / 'checks.json', checks)
    # Never bind a streaming tee log before the process has finished writing it.
    outputs = {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and p.suffix != '.log'}
    receipt = dict(status='completed', source=provenance, inputs=data['manifest'],
                   frozen_tensor_digests=before, code=code_digests(), outputs=outputs,
                   repository_commit=os.environ.get('GITHUB_SHA'), run_id=os.environ.get('GITHUB_RUN_ID'),
                   started_unix=started, finished_unix=time.time(), python=platform.python_version(),
                   torch=torch.__version__, device=torch.cuda.get_device_name(0))
    write_json(out / 'resolved_artifact_spec.json', receipt)
    report('COMPONENT_FINAL', {k:v for k,v in summary.items() if k != 'results'})


def verify(source: Path, out: Path) -> None:
    receipt = json.loads((out / 'resolved_artifact_spec.json').read_text())
    for relative, digest in receipt['outputs'].items():
        if sha(out / relative) != digest:
            raise RuntimeError('output digest mismatch: ' + relative)
    for path, digest in receipt['code'].items():
        if sha(Path(path)) != digest:
            raise RuntimeError('code digest mismatch: ' + path)
    provenance = validate_source(source)
    if provenance != receipt['source']:
        raise RuntimeError('source provenance changed')
    verification_dir = out / 'verification'; verification_dir.mkdir(exist_ok=True)
    device = torch.device('cuda')
    data = load_data(device, verification_dir)
    confirm_data_replay(data, verification_dir, source)
    if data['manifest'] != receipt['inputs'] or frozen_data_digests(data) != receipt['frozen_tensor_digests']:
        raise RuntimeError('input replay mismatch')
    replay = []
    summary = json.loads((out / 'summary.json').read_text())
    for seed in SEEDS:
        configure_reproducible_torch(seed, device, fast_cuda=True)
        adapter, graph, base, graph_payload = load_warm_start(source, seed, device)
        initial_a, initial_g = cpu_state(adapter), cpu_state(graph)
        for name in ARMS:
            payload = torch.load(out / str(seed) / (name + '.pt'), map_location=device, weights_only=False)
            adapter.load_state_dict(payload['adapter']); graph.load_state_dict(payload['graph'])
            if payload['initial_adapter_sha256'] != state_digest(initial_a) or payload['initial_graph_sha256'] != state_digest(initial_g):
                raise RuntimeError('different warm start')
            if not ARMS[name][0] and not state_difference(cpu_state(adapter), initial_a)['exact']:
                raise RuntimeError('frozen adapter mismatch')
            if not ARMS[name][1] and not state_difference(cpu_state(graph), initial_g)['exact']:
                raise RuntimeError('frozen graph mismatch')
            with torch.no_grad():
                predicted = episode(data, data['ridge'], data['support'], graph)
                fit, tune = assemble(data, predicted, data['ridge'])
                scores = score_vector(adapter, fit, tune, data, payload['best'])
                fixed_scores = score_vector(adapter, fit, tune, data, payload['fixed_policy'])
            with np.load(out / str(seed) / (name + '_arrays.npz'), allow_pickle=False) as z:
                np.testing.assert_allclose(scores, z['tune_scores'], rtol=0, atol=1e-7)
                np.testing.assert_allclose(fixed_scores, z['fixed_policy_tune_scores'], rtol=0, atol=1e-7)
                np.testing.assert_allclose(predicted.cpu().numpy(), z['response64'], rtol=1e-6, atol=1e-7)
            if abs(float(scores.mean())-payload['best']['tune_pd']) > 1e-7:
                raise RuntimeError('direct selected-policy replay mismatch')
            replay.append(dict(seed=seed, name=name, tune_pd=float(scores.mean())))
    final = dict(status='verified', run_id=os.environ.get('GITHUB_RUN_ID'),
                 checked_output_digests=len(receipt['outputs']), checked_inputs=len(receipt['inputs']),
                 replayed_checkpoints=len(replay), replays=replay, frozen_components_exact=True,
                 source_and_graph_exact=True, hold_response_arrays_read=0,
                 training_receipt_sha256=sha(out / 'resolved_artifact_spec.json'),
                 completed_execution_log_sha256=sha(out / 'execution.log'),
                 summary_sha256=sha(out / 'summary.json'))
    write_json(verification_dir / 'verified_receipt.json', final)
    report('COMPONENT_VERIFIED', final)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-study', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    (verify if args.verify else train)(args.source_study, args.output)


if __name__ == '__main__':
    main()
