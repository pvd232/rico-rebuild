"""Run AdaPert reconstruction, released TxPert architecture, then heterogeneous fusion.

Native reproduction results are never counted as RICO target attainment. Held-out
labels are used only after validation selection; training is resumable per epoch.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.nn import functional as F

from tools.paper_reproduction.adapert_model import AdaptiveContext
from tools.paper_reproduction.native_data import prepare, save_json, sha


def seed_all(seed: int) -> None:
    """Initialize Python, NumPy and device RNGs for a separately declared trial."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def graph_object(graphs: dict, device: str) -> SimpleNamespace:
    """Supply the released encoder's graph interface without rebuilding edge order."""
    return SimpleNamespace(graph_dict={n: (e[0].to(device), e[1].to(device), e[2])
                                     for n, e in graphs.items()})


def make_model(kind: str, data: dict, root: Path, device: str, temperature: float = 1.):
    """Instantiate paper modules without any RICO teacher or donor memory."""
    if kind in ('adapert', 'fusion'):
        return AdaptiveContext(graph_object(data['graphs'], device), data['semantics'].to(device),
            len(data['metadata']['genes']), heterogeneous=kind == 'fusion',
            temperature=temperature, device=device).to(device)
    from gspp.models.txpert import TxPert
    cfg = OmegaConf.to_container(OmegaConf.load(root / 'TxPert/configs/config-gat.yaml'), resolve=True)
    args = copy.deepcopy(cfg['model'])
    for key in ('model_type', 'slow_benchmark'):
        args.pop(key)
    args['cntr_model_args'] = args.pop('cntr_model')
    args['pert_model_args'] = args.pop('pert_model')
    model = TxPert(input_dim=5000, output_dim=5000, adata_output_dim=5000,
        graph=graph_object(data['native_graphs'], device), device=device, **args).to(device)
    return model


def txpert_forward(model, control: torch.Tensor, ids: torch.Tensor,
                   cached_nodes: torch.Tensor | None = None):
    """Vectorize only the released model's single-perturbation summation.

    Released controls use the -1 embedding when omit_cntr=False. The cache's last
    ID is that same embedding. Perturbed samples include both target and ctrl.
    """
    basal, mean, logvar = model.cntr_model(control)
    nodes = model.pert_model(model.edge_index, model.edge_weight, basal) if cached_nodes is None else cached_nodes
    is_perturbed = ids != len(nodes) - 1
    effect = nodes[ids] + nodes[-1] * is_perturbed[:, None]
    pred = model.decoder(basal + effect)
    return pred, (mean, logvar)


@torch.no_grad()
def forward_parity(model, data: dict) -> dict:
    """Check accelerated TxPert lookup against its unmodified released forward."""
    train = data['datasets']['train']; model.eval()
    rows = torch.arange(min(16, len(train['x'])))
    control = train['controls'][train['control_index'][rows]].cuda()
    ids = train['node'][rows].cuda()
    old_ids = [[int(p), -1] if int(p) != len(data['names'])-1 else ['ctrl'] for p in ids]
    # Released forward cannot index the string 'ctrl' when omit_cntr=False;
    # use the native numeric -1 sentinel consistently for control samples.
    old_ids = [[-1] if p == ['ctrl'] else p for p in old_ids]
    native, _, _ = model(control, old_ids, torch.zeros(len(ids), 2, device='cuda'))
    fast, _ = txpert_forward(model, control, ids)
    error = float((native-fast).abs().max())
    if error > 1e-6:
        raise ValueError(f'Released TxPert forward mismatch: {error}')
    return {'maximum_absolute_error': error, 'rows': len(ids), 'scope': 'eval-mode lookup vectorization'}


@torch.no_grad()
def evaluate(model, kind: str, dataset: dict, global_control: torch.Tensor,
             ctrl_id: int, retain: bool = False) -> tuple[dict, dict | None]:
    """Evaluate deterministic unique control/perturbation groups with exact cell weights."""
    model.eval()
    if kind == 'txpert':
        nodes = model.pert_model(model.edge_index, model.edge_weight, None)
    else:
        nodes = model.node_states()
    valid = dataset['group_node'] != ctrl_id
    pids = dataset['group_node'][valid].cuda()
    gids = dataset['group_control'][valid]
    control = dataset['controls'][gids].cuda()
    truth = dataset['group_truth'][valid].cuda().double()
    count = dataset['group_count'][valid].cuda().double()
    predictions, selected_nodes = [], []
    for start in range(0, len(pids), 64):
        sl = slice(start, start+64)
        if kind == 'txpert':
            predicted, _ = txpert_forward(model, control[sl], pids[sl], nodes)
        else:
            predicted, extra = model(control[sl], pids[sl], nodes)
            selected_nodes.append(extra['selected_nodes'])
        predictions.append(predicted.double())
    pred = torch.cat(predictions)
    unique, inv = torch.unique(pids, sorted=True, return_inverse=True)
    denominator = torch.zeros(len(unique), device='cuda', dtype=torch.float64).index_add_(0, inv, count)
    grouped = []
    for a in (pred, truth, control.double()):
        sums = torch.zeros(len(unique), a.shape[1], device='cuda', dtype=torch.float64)
        sums.index_add_(0, inv, a * count[:, None])
        grouped.append(sums / denominator[:, None])
    pred_mean, truth_mean, matched = grouped
    outputs = {}
    for name, baseline in [('batch_matched', matched), ('global_control', global_control.cuda().double()[None])]:
        x, y = pred_mean - baseline, truth_mean - baseline
        x = x-x.mean(1, keepdim=True); y = y-y.mean(1, keepdim=True)
        scores = (x*y).sum(1) / (x.norm(dim=1)*y.norm(dim=1)).clamp_min(1e-30)
        outputs[name+'_gene_PD'] = float(scores.mean())
        if retain:
            outputs[name+'_per_perturbation'] = scores.cpu().tolist()
    outputs['perturbations'] = len(unique)
    if selected_nodes:
        counts = torch.cat(selected_nodes)
        outputs['selected_nodes_mean'] = float(counts.mean())
        outputs['selected_nodes_empty_fraction'] = float((counts == 0).float().mean())
    arrays = None if not retain else {'perturbation_ids': unique.cpu().numpy(),
        'predicted_expression': pred_mean.cpu().float().numpy(),
        'observed_expression': truth_mean.cpu().float().numpy(),
        'matched_controls': matched.cpu().float().numpy()}
    if not all(np.isfinite(v) for v in outputs.values() if isinstance(v, float)):
        raise ValueError('Nonfinite validation metric')
    return outputs, arrays


def save_checkpoint(path: Path, model, optimizer, epoch: int, best: float, history: list, config: dict) -> None:
    """Save model, optimizer and all RNG state for a genuine continuation."""
    temp = path.with_suffix('.tmp')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'epoch': epoch, 'best_val': best, 'history': history, 'config': config,
        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
        'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}, temp)
    temp.replace(path)


def run(kind: str, data: dict, args, campaign_start: float) -> dict:
    """Train one full predictor, freeze validation selection, then evaluate native test."""
    folder = args.out / kind; folder.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    model = make_model(kind, data, args.root, 'cuda')
    if kind == 'txpert':
        save_json(folder/'forward_parity.json', forward_parity(model, data))
    train = data['datasets']['train']
    x = train['x'].cuda(); ids = train['node'].cuda()
    ci = train['control_index'].cuda(); controls = train['controls'].cuda()
    deg = data['deg'].cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    config = {'kind': kind, 'seed': args.seed, 'epochs_requested': args.epochs,
        'batch_size': 64, 'learning_rate': .001, 'weight_decay': 0.,
        'optimizer': 'AdamW; no scheduler (training configuration not released)',
        'drop_last': True, 'surface': data['metadata']['surface'], 'max_stage_seconds': args.stage_seconds,
        'selection_metric': 'validation batch-matched gene Pearson Delta',
        'node_temperature': 1. if kind != 'txpert' else None,
        'node_threshold': model.threshold if kind != 'txpert' else None,
        'lambda_non': .01 if kind != 'txpert' else None, 'lambda_align': .1 if kind != 'txpert' else None,
        'RICO_target_eligible': False, 'production_promotion': False,
        'source': os.environ.get('GITHUB_SHA'), 'run_id': os.environ.get('GITHUB_RUN_ID')}
    history = []; best = -float('inf'); start_epoch = 0
    if (folder/'last.pt').exists():
        state = torch.load(folder/'last.pt', map_location='cuda', weights_only=False)
        if state['config'] != config:
            raise ValueError('Resume configuration differs')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        start_epoch, best, history = state['epoch'], state['best_val'], state['history']
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([r.cpu() for r in state['cuda_rng']])
    save_json(folder/'config.json', config)
    start = time.monotonic(); status = 'completed'
    print('TRAIN_STARTED', kind, 'parameters', sum(p.numel() for p in model.parameters()), flush=True)
    for epoch in range(start_epoch+1, args.epochs+1):
        model.train(); order = torch.randperm(len(x), device='cuda')
        totals = {}; batches = 0; epoch_start = time.monotonic()
        for index in range(0, len(x)-63, 64):
            rows = order[index:index+64]; control = controls[ci[rows]]
            if kind == 'txpert':
                prediction, (mean, logvar) = txpert_forward(model, control, ids[rows])
                loss, terms = model.loss(prediction, mean, logvar, x[rows])
            else:
                prediction, extra = model(control, ids[rows])
                loss, terms = model.loss(prediction, x[rows], control, deg[ids[rows]], extra, data['huber_delta'])
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite {kind} loss at epoch {epoch}')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            if epoch == start_epoch+1 and batches == 0:
                gradient = {n: float(v.grad.norm()) if v.grad is not None else None
                            for n, v in model.named_parameters()}
                save_json(folder/'initial_gradients.json', gradient)
                if kind != 'txpert' and not any(v and v > 0 for n, v in gradient.items() if n.startswith('score_')):
                    raise RuntimeError('Sparse selection scorer is disconnected')
            optimizer.step()
            for name, value in terms.items():
                totals[name] = totals.get(name, 0.) + float(value.detach() if torch.is_tensor(value) else value)
            batches += 1
            if batches == 1 or batches % 250 == 0:
                progress = {'kind': kind, 'epoch': epoch, 'batch': batches,
                    'batches_per_epoch': len(x)//64, 'loss': float(loss.detach()),
                    'elapsed_seconds': time.monotonic()-start}
                save_json(args.out/'progress.json', progress)
                print('TRAIN_PROGRESS', json.dumps(progress), flush=True)
        validation, _ = evaluate(model, kind, data['datasets']['val'], data['global_control'], len(data['names'])-1)
        row = {'epoch': epoch, 'losses': {n:v/batches for n,v in totals.items()},
               'validation': validation, 'epoch_seconds': time.monotonic()-epoch_start,
               'elapsed_seconds': time.monotonic()-start}
        history.append(row)
        score = validation['batch_matched_gene_PD']
        if score > best:
            best = score
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'validation': validation,
                        'config': config}, folder/'best.pt')
        save_json(folder/'history.json', {'history': history})
        save_checkpoint(folder/'last.pt', model, optimizer, epoch, best, history, config)
        print('TRAIN_EPOCH', kind, json.dumps(row), flush=True)
        if time.monotonic()-start >= args.stage_seconds or time.monotonic()-campaign_start >= args.total_seconds:
            status = 'budget_limited'; break
    selection = torch.load(folder/'best.pt', map_location='cuda', weights_only=False)
    save_json(folder/'selection.json', {'epoch': selection['epoch'], 'validation': selection['validation'],
                                      'test_used_for_selection': False, 'status': status})
    model.load_state_dict(selection['model'])
    test, arrays = evaluate(model, kind, data['datasets']['test'], data['global_control'], len(data['names'])-1, True)
    np.savez_compressed(folder/'native_test_predictions.npz', **arrays)
    result = {'kind': kind, 'status': status, 'completed_epochs': history[-1]['epoch'],
        'selected_epoch': selection['epoch'], 'validation': selection['validation'], 'native_test': test,
        'elapsed_seconds': time.monotonic()-start, 'RICO_target_passed': False,
        'scope': 'author-native data; AdaPert reconstruction assumptions apply; not RICO benchmark',
        'parameter_count': sum(p.numel() for p in model.parameters())}
    save_json(folder/'result.json', result)
    print('STAGE_COMPLETE', json.dumps(result), flush=True)
    del model, optimizer, x, ids, ci, controls, deg, selection
    torch.cuda.empty_cache()
    return result


def main() -> None:
    """Enforce the requested order and preserve failures separately from negative results."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--stage-seconds', type=int, default=6600)
    parser.add_argument('--total-seconds', type=int, default=20400)
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('Dedicated L4 CUDA device required')
    torch.set_num_threads(4)
    start = time.monotonic(); data = prepare(args.root, args.out)
    save_json(args.out/'native_data_contract.json', data['metadata'])
    results = []
    for kind in ('adapert', 'txpert', 'fusion'):
        if time.monotonic()-start >= args.total_seconds:
            break
        result = run(kind, data, args, start); results.append(result)
        save_json(args.out/'results.json', {'stages': results, 'target': .620, 'RICO_target_passed': False})
    save_json(args.out/'completion.json', {'native_stages_completed': [r['kind'] for r in results],
        'target': .620, 'RICO_target_passed': False,
        'remaining': 'Retrain on exact RICO split/data surface, then matched multi-seed confirmation',
        'elapsed_seconds': time.monotonic()-start})


if __name__ == '__main__':
    main()
