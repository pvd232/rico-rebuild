"""Capped checkpoint attribution for the historical heterogeneous baseline gap."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from diagnose_decoder_pressure import load_environment, load_model
from check_shared_mechanism_decoder import evaluate, j
from probe_joint_process_activity import prepare, sha
from rico.domain.regulatory_gain_control import evidence_maps, project_spectral_ball_


@torch.no_grad()
def transplant_shared(model, baseline):
    """Copy every inherited tensor explicitly; preserve AG eta and extra gates."""
    target = model.state_dict()
    copied, partial = [], []
    for name, value in baseline.items():
        if name == 'core.eta':
            continue  # Hetero has no AG gates; its zero eta would disable them.
        if name not in target:
            raise ValueError('Unmapped baseline tensor: ' + name)
        if value.shape == target[name].shape:
            target[name].copy_(value); copied.append(name)
        elif name in ('core.layers.0.gate', 'core.layers.1.gate'):
            assert value.shape == (8, 128) and target[name].shape == (12, 128)
            target[name][:8].copy_(value); partial.append(name)
        else:
            raise ValueError('Unmapped baseline shape: ' + name)
    return dict(copied=copied, first_eight_gate_rows=partial,
                retained_AG_eta=float(model.core.eta))


def block(name, baseline_names):
    if name.startswith('shared_decoder.'):
        return 'decoder'
    if name.startswith('activity.'):
        return 'activity'
    if name.startswith('core.student.'):
        return 'student'
    if not name.startswith('core.'):
        return 'retrieval_scorer'
    if name in baseline_names:
        return 'established_graph'
    return 'AG_specific'


def optimizer_summary(saved):
    opt = saved['optimizer']
    return dict(groups=[{k: v for k, v in g.items() if k != 'params'} | {'parameters': len(g['params'])}
                        for g in opt['param_groups']],
                step_range=[min(float(s['step']) for s in opt['state'].values()),
                            max(float(s['step']) for s in opt['state'].values())])


def main():
    p = argparse.ArgumentParser()
    for k in ('run', 'graph-run', 'regulatory-assets', 'baseline', 'parent', 'out'):
        p.add_argument('--' + k, type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True); start = time.perf_counter()
    env = load_environment(a, 'integration.json')
    training, graph, ctx, fit, ep, keys, shift, truth, offsets = env
    model, cfg, control = load_model(a, env, 'decoder_control', '')
    real = torch.load(a.run / 'real.pt', map_location='cuda', weights_only=True)
    assert sha(a.run / 'real.pt') == training['arms']['real']['checkpoint_sha256']
    baseline = torch.load(a.baseline, map_location='cuda', weights_only=True)
    parent = torch.load(a.parent, map_location='cuda', weights_only=True)
    assert sha(a.baseline) == '764476081e97ac69e1509ca5bfaee28f5d277a6ddcf3c573959d026a9c0b2c12'
    assert sha(a.parent) == training['parent_sha256']
    idx = torch.randperm(len(keys), device='cuda', generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor = (idx, prepare(ep, ep.roots['fit'][idx]))
    result = dict(status='in_progress', execution={k: os.environ.get(k) for k in ('GITHUB_SHA', 'GITHUB_RUN_ID')},
                  baseline_sha256=sha(a.baseline), parent_sha256=sha(a.parent),
                  control_sha256=sha(a.run / 'decoder_control.pt'), real_sha256=sha(a.run / 'real.pt'),
                  graph_sha256=training['graph_sha256'], config=cfg,
                  protocol='Checkpoint attribution only; no fitting or held-out gradients. Rewinds are interventions, not final models. All 82 TUNE and 272 HOLD rows; fixed 128 FIT monitor.',
                  optimizer=dict(baseline=optimizer_summary(baseline), AG_parent=optimizer_summary(parent),
                                 continued_control=optimizer_summary(control)), scores={})
    def write():
        (a.out / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    def score(label):
        scores, arrays = evaluate(model, ctx, keys, shift, truth, monitor, offsets)
        result['scores'][label] = scores; write()
        print('RECOVERY_SCORE', label, json.dumps(scores), flush=True)
        return arrays

    end = copy.deepcopy(model.state_dict())
    score('continued_control_shared_decoder')
    original_forward = model.shared_decoder.forward
    model.shared_decoder.forward = lambda coeff, activity: 2 * coeff @ ctx['decoder'].T
    score('continued_control_inherited_decoder')
    state = model.state_dict()
    with torch.no_grad():
        for name, value in parent['state_dict'].items():
            state[name].copy_(value)
    score('AG_parent_original')
    project_spectral_ball_(evidence_maps(model.core), 1.)
    bounded = copy.deepcopy(model.state_dict())
    score('AG_parent_bounded')
    model.core.active[8:] = [False] * 4
    score('AG_parent_bounded_regulatory_off')
    model.core.active[8:] = [True] * 4

    # Partition the continuation updates. Each intervention reverts one block
    # to the bounded parent while retaining all other final control parameters.
    result['rewind_parameters'] = {}
    for group in ('student', 'retrieval_scorer', 'established_graph', 'AG_specific'):
        model.load_state_dict(end, strict=True)
        state = model.state_dict(); changed = []
        with torch.no_grad():
            for name, value in state.items():
                if block(name, baseline['state_dict']) == group:
                    # Expanded gates straddle established and AG blocks.
                    if name in ('core.layers.0.gate', 'core.layers.1.gate'):
                        value[:8].copy_(bounded[name][:8])
                    else:
                        value.copy_(bounded[name])
                    changed.append(name)
            if group == 'AG_specific':
                for name in ('core.layers.0.gate', 'core.layers.1.gate'):
                    state[name][8:].copy_(bounded[name][8:]); changed.append(name + '[8:]')
        result['rewind_parameters'][group] = changed
        score('rewind_' + group)

    model.load_state_dict(bounded, strict=True)
    result['transplant'] = transplant_shared(model, baseline['state_dict'])
    score('baseline_shared_with_trained_bounded_AG')
    model.core.active[8:] = [False] * 4
    replay = score('baseline_shared_regulatory_off')
    result['baseline_replay'] = {}
    for split in ('tune', 'hold'):
        archive = np.load(a.baseline.parent / (split + '.npz'), allow_pickle=False)
        np.testing.assert_array_equal(archive['perts'], ctx['perts'][split])
        delta = replay[split]['prediction'] - torch.as_tensor(archive['gene_delta'], device='cuda')
        result['baseline_replay'][split] = dict(max_abs=float(delta.abs().max()), rms=float(delta.square().mean().sqrt()))
        assert float(delta.abs().max()) < 5e-6
    model.core.active[8:] = [True] * 4
    model.shared_decoder.forward = original_forward
    # Keep the jointly trained signed activity channels and shared decoder in
    # this final attribution; only the inherited backbone is transplanted.
    state = model.state_dict()
    with torch.no_grad():
        for name, value in real['state_dict'].items():
            if name.startswith(('activity.', 'shared_decoder.')):
                state[name].copy_(value)
    model.activity.enabled = True; model.activity.shuffled = False
    score('baseline_shared_bounded_AG_and_learned_activity')
    result.update(status='complete', seconds=time.perf_counter() - start,
                  peak_cuda_GB=torch.cuda.max_memory_allocated() / 2**30)
    write(); print('BASELINE_RECOVERY_AUDIT_RESULT ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
