"""L4 parity and timing gate against the completed reviewed checkpoint."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from rico.experiments.archive import direct_mil_regulatory_graph as rg
from rico.domain.resident_regulatory_graph import ResidentRegulatoryEpisodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--chunk', type=int, default=64)
    p.add_argument('--cis-gate', choices=('learned', 'unit'), default='learned')
    args = p.parse_args()
    args.assets = args.reference / 'regulatory_assets'
    args.architecture, args.execution = 'typed', 'reference'
    j = rg.j
    j.stage.d.PRESERVE_QUERY_CORE = True
    torch.backends.mha.set_fastpath_enabled(False)
    j.c.base.seed_all(123460)
    ctx, _, fit, ep, keys, shift, _ = rg.setup(args)
    rep = ResidentRegulatoryEpisodes.from_episode(ep, args.chunk)
    rctx = dict(ctx, graph=rep.fixed_descriptors)
    checkpoint = torch.load(args.reference / 'regulatory/s123460/model.pt', map_location='cuda', weights_only=True)
    models, configs = {}, {}
    initial = {}
    archived_initial = json.loads((args.reference/'regulatory/s123460/initialization.json').read_text())
    for execution, episode in [('reference', ep), ('resident', rep)]:
        m, cfg = rg.model_for(123460, 'regulatory', fit, episode, args.chunk, architecture='typed',
                             distillation_weight=1., initial_regulatory_share=.05, execution=execution, cis_gate=args.cis_gate)
        initial[execution] = dict(full_sha256=j.state_hash(m.state_dict().items()), shared_sha256=j.shared_hash(m),
                                  cuda_rng_sha256=j.state_hash([('rng',torch.cuda.get_rng_state())]))
        for key, value in initial[execution].items():
            assert value == archived_initial[key], (execution, key, value, archived_initial[key])
        m.load_state_dict(checkpoint['state_dict'], strict=True)
        models[execution], configs[execution] = m, cfg
    idx = torch.randperm(len(keys), device='cuda', generator=torch.Generator(device='cuda').manual_seed(132161))[:128]
    hidden = ep.hide(idx, torch.Generator(device='cuda').manual_seed(132331))
    evidence = dict(cis_gate=args.cis_gate, matched_initialization=initial)
    if args.cis_gate == 'unit':
        _, gate = models['resident'].core.all_evidence()
        offset = len(rep.regulatory['occupancy_gene'])
        assert torch.equal(gate[offset:], torch.ones_like(gate[offset:]))
        assert not any(p.requires_grad for p in models['resident'].core.cis_encoder.parameters())
        evidence['cis_gates_exactly_one'] = True
        del gate
    gradients, predictions, losses = {}, {}, {}
    for execution, model in models.items():
        model.eval()
        total, parts, query, _ = j.r.objective(model, ctx if execution == 'reference' else rctx, fit, keys, idx,
                                              ep if execution == 'reference' else rep, hidden, configs[execution])
        total.backward()
        gradients[execution] = {n:None if v.grad is None else v.grad.detach().clone() for n,v in model.named_parameters() if v.requires_grad}
        losses[execution] = {k:float(v.detach()) for k,v in parts.items()}
        predictions[execution] = query.detach()
        model.zero_grad(set_to_none=True)
        del total, parts, query
    torch.testing.assert_close(predictions['reference'], predictions['resident'], rtol=2e-5, atol=2e-6)
    errors = {}
    for name, expected in gradients['reference'].items():
        actual = gradients['resident'][name]
        if expected is None or actual is None:
            assert expected is None and actual is None, name
            continue
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=3e-6, msg=lambda s: name + ': ' + s)
        errors[name] = float((expected - actual).abs().max())
    evidence.update(query_max_abs=float((predictions['reference'] - predictions['resident']).abs().max()),
                    gradient_max_abs=max(errors.values()), gradient_errors=errors, losses=losses)
    print('PARITY', json.dumps({k:v for k,v in evidence.items() if k != 'gradient_errors'}), flush=True)
    del gradients, predictions

    # Poison both the root and all withheld donor values on the real topology.
    for mask in (None, hidden):
        roots = ep.roots['fit'][idx[:1]]
        altered = ep.values.clone()
        altered[idx[0]] += 1000
        if mask is not None:
            altered[mask] -= 2000
        before, after = rep.prepare(roots, mask), rep.prepare(roots, mask, altered)
        torch.testing.assert_close(before['seed'], after['seed'], rtol=0, atol=0)
    evidence['poison_checks_passed'] = True

    # Replay FIT/TUNE/HOLD with the SAME trained weights, including readout.
    replays = {}
    for execution, model in models.items():
        pred = j.a.current_predictions(model, ctx if execution == 'reference' else rctx, keys, shift)
        replays[execution] = pred
    evidence['replay'] = {}
    for split in j.x.SPLITS:
        left, right = replays['reference'][split], replays['resident'][split]
        for name in left:
            if np.asarray(left[name]).dtype.kind in 'USO':
                np.testing.assert_array_equal(left[name], right[name])
            else:
                np.testing.assert_allclose(left[name], right[name], rtol=5e-4, atol=5e-6)
        evidence['replay'][split] = dict(gene_delta_max_abs=float(np.max(np.abs(left['gene_delta'] - right['gene_delta']))))
        if split in ('tune', 'hold'):
            truth = j.c.load(j.r.SOURCE/'truth'/f'{split}.npz')['historical']
            scores = {e:float(j.c.panel.pearson_delta(replays[e][split]['gene_delta'], truth)) for e in replays}
            assert abs(scores['resident'] - scores['reference']) < 1e-6
            evidence['replay'][split]['PD'] = scores
    del replays
    print('REPLAY', json.dumps(evidence['replay']), flush=True)

    times = {}
    for execution, model in models.items():
        model.train()
        opt = j.optimizer(model, configs[execution])
        elapsed = []
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for step in range(4):
            torch.cuda.manual_seed(555 + step)
            torch.cuda.synchronize()
            start = time.perf_counter()
            total, parts, _, _ = j.r.objective(model, ctx if execution == 'reference' else rctx, fit, keys, idx,
                                              ep if execution == 'reference' else rep, hidden, configs[execution])
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            model.core.constrain()
            torch.cuda.synchronize()
            elapsed.append(time.perf_counter() - start)
            print('STEP', execution, step, elapsed[-1], flush=True)
            del total, parts
        times[execution] = dict(warmup_seconds=elapsed[0], measured_seconds=elapsed[1:],
                                median_seconds=statistics.median(elapsed[1:]), peak_allocated_GB=torch.cuda.max_memory_allocated()/1e9,
                                peak_reserved_GB=torch.cuda.max_memory_reserved()/1e9)
        model.zero_grad(set_to_none=True)
        del opt
    evidence['timing'] = times
    evidence['speedup'] = times['reference']['median_seconds'] / times['resident']['median_seconds']
    evidence['passed'] = True
    evidence['chunk'] = args.chunk
    evidence['asset_receipt_sha256'] = j.c.base.sha(args.assets/'asset_receipt.json')
    evidence['source_sha256'] = {name:j.c.base.sha(Path(name)) for name in (
        'src/rico/domain/resident_regulatory_graph.py',
        'src/rico/domain/typed_regulatory_response_graph.py',
        'src/rico/experiments/archive/direct_mil_regulatory_graph.py',
        'src/rico/experiments/archive/direct_mil_joint_hetero.py',
        'src/rico/experiments/archive/direct_mil_expanded_recovery.py')}
    evidence['scope'] = 'Same trained checkpoint; full FIT objective/backward/optimizer, no subsampling or precision change; deterministic mode retained'
    j.c.write(args.out/'verification.json', evidence)
    print('VERIFIED', json.dumps({k:v for k,v in evidence.items() if k != 'gradient_errors'}), flush=True)


if __name__ == '__main__':
    main()
