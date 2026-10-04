"""Exploratory eight-update feature ablations; verification explicitly waived by user."""
from __future__ import annotations
import copy
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_loss_panel as panel


def main() -> None:
    """Retrain early/late graph readouts with fixed teacher, memory, loss and budget."""
    args = panel.arguments()
    args.out.mkdir(parents=True, exist_ok=False)
    root = args.out
    captured = {}
    original = panel.prior.repair_panel.full_ag
    def capture(options, raw, verification=False):
        """Retain the existing non-AG feature blocks before the AG initializer replaces them."""
        captured.update(blocks=raw['blocks'], masks=raw['masks'], normalizers=raw['normalizers'])
        return original(options, raw, verification=verification)
    panel.prior.repair_panel.full_ag = capture
    try:
        data = panel.prepare(args)
    finally:
        panel.prior.repair_panel.full_ag = original
    template = panel.initialize(data, args.seed)
    initial = {k: v.detach().clone() for k, v in template.state_dict().items()}
    genept = data['genept'].clone()
    mask = genept.square().sum(1) > 0
    fit = genept[data['indices']['fit']][mask[data['indices']['fit']]].double()
    center = fit.mean(0)
    scale = (fit - center).square().mean().sqrt()
    genept = ((genept - center.float()) / scale.float()).masked_fill(~mask[:, None], 0)
    np.savez_compressed(root / 'replacement_normalizers.npz', **captured['normalizers'],
                        genept_center=center.cpu().numpy(), genept_scale=scale.cpu().numpy())
    variants = {'ag': (data['blocks'], data['masks']),
                'raw_priors': (captured['blocks'], captured['masks']),
                'genept': ({'genept': genept}, {'genept': mask}),
                'no_node_features': ({k: torch.zeros_like(v) for k, v in data['blocks'].items()},
                                     {k: torch.ones_like(v) for k, v in data['masks'].items()})}
    schedule = [('late', 'ag'), ('late', 'no_node_features'), ('late', 'raw_priors'),
                ('late', 'genept'), ('early', 'raw_priors'), ('early', 'genept')]
    policy = {'seed': args.seed, 'updates': args.steps, 'fixed_report_step': args.steps,
              'schedule': schedule, 'loss': 'MSE + 0.2 coefficient-correlation + teacher',
              'verification': 'Skipped by explicit user override; exploratory only',
              'teacher_memory_controls_decoder_shift': 'unchanged and frozen',
              'shared_initialization': 'Same-shape non-adapter tensors copied from AG initialization',
              'caveat': 'Feature substitution changes adapter capacity; FIT controls remain in-sample',
              'run_id': os.environ.get('GITHUB_RUN_ID'), 'source': os.environ.get('GITHUB_SHA'),
              'inputs': data['hashes'], 'production_promotion': False}
    panel.write_json(root / 'policy.json', policy)
    results = []
    print('QUICK_START', json.dumps({k: v for k, v in policy.items() if k != 'inputs'}), flush=True)
    weights = panel.architecture.LossWeights()
    del template, fit
    for arm, feature in schedule:
        args.arm = arm
        blocks, masks = variants[feature]
        current = dict(data, blocks=blocks, masks=masks, truth_tensors=dict(data['truth_tensors']))
        model = panel.initialize(current, args.seed)
        state = model.state_dict()
        for name, value in initial.items():
            if not name.startswith('blocks.') and name in state and state[name].shape == value.shape:
                state[name] = value
        model.load_state_dict(state)
        optimizer = torch.optim.AdamW(model.parameters(), lr=panel.base.LR,
                                      weight_decay=panel.base.WD, fused=True)
        folder = root / (arm + '_' + feature)
        folder.mkdir()
        started = time.monotonic()
        history = []
        for step in range(args.steps + 1):
            update = None
            if step:
                update = panel.architecture.exact_train_step(model, current, arm, optimizer,
                                                            args.chunk_size, weights)
            if step in (0, 4, args.steps):
                metrics, outputs = panel.evaluate(model, current, args, weights)
                row = {'step': step, 'metrics': metrics, 'elapsed_seconds': time.monotonic() - started}
                history.append(row)
                panel.write_json(folder / 'history.json', history)
                print('QUICK_STEP', arm, feature, step,
                      'FIT_PD', metrics['fit']['gene_PearsonDelta'],
                      'TUNE_PD', metrics['tune']['gene_PearsonDelta'], flush=True)
                del outputs
        panel.write_json(folder / 'fixed_checkpoint.json', {'step': args.steps, 'selection': 'none; fixed before training'})
        with np.load(data['scoring'], allow_pickle=False) as archive:
            truth = np.asarray(archive['global_delta_hold'], np.float32)
        current['truth_tensors']['hold'] = torch.as_tensor(truth, dtype=torch.float64, device=data['device'])
        metrics, outputs = panel.evaluate(model, current, args, weights, include_hold=True)
        torch.save({'state_dict': model.state_dict(), 'seed': args.seed, 'arm': arm,
                    'features': feature, 'step': args.steps, 'verification': 'not performed'}, folder / 'model.pt')
        np.savez_compressed(folder / 'predictions.npz',
                            **{split + '_gene_delta': fields['gene_delta'].cpu().numpy() for split, fields in outputs.items()},
                            **{split + '_perts': data['perts'][split] for split in outputs})
        result = {'arm': arm, 'features': feature, 'step': args.steps,
                  'FIT_PD': metrics['fit']['gene_PearsonDelta'],
                  'TUNE_PD': metrics['tune']['gene_PearsonDelta'],
                  'HOLD_PD': metrics['hold']['gene_PearsonDelta'],
                  'parameters': sum(p.numel() for p in model.parameters()),
                  'elapsed_seconds': time.monotonic() - started,
                  'verification': 'skipped by user; exploratory'}
        results.append(result)
        panel.write_json(folder / 'result.json', result)
        panel.write_json(root / 'results.json', results)
        print('QUICK_RESULT', json.dumps(result), flush=True)
        del model, optimizer, state, outputs, current
        torch.cuda.empty_cache()
    print('QUICK_DONE', json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
