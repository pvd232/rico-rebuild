"""Three matched joint optimization steps; full response objective and backbone.

Run with an external 90-second timeout. This checks integration and gradient
flow, and cannot establish converged generalization performance.
"""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from build_regulatory_activity_graph import ROOT, sha
from directed_activity_features import RELATIONS, features, row_pd
from rico.domain.joint_activity_input import JointActivityCore
from rico.experiments import direct_mil_joint_hetero as j


def prepare(ep, roots, hidden=None, chunk=64):
    return dict(roots=roots, hidden=hidden,
                packs=[ep.prepare(roots[start:start + chunk], hidden) for start in range(0, len(roots), chunk)])


class PreparedEpisodes:
    def __init__(self, original, batches):
        self.original = original
        self.batches = {(idx.data_ptr(), hidden.data_ptr()): prepare(original, original.roots['fit'][idx], hidden)
                        for idx, hidden in batches}

    def build(self, idx, hidden=None):
        return self.batches[idx.data_ptr(), hidden.data_ptr()]


@torch.no_grad()
def evaluate(model, ctx, keys, shift, truth):
    saved = model.log_temperature.clone()
    scores = {}
    model.eval()
    try:
        model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
        for split in ('tune', 'hold'):
            identity = ctx['student_features'][split]
            query = model.query(identity, ctx['graph'][split])
            coeff, _ = model.retrieve(query, identity, ctx['student_features']['fit'], keys, ctx['memory'])
            pred = 2. * (coeff @ torch.as_tensor(ctx['decoder'].T, device='cuda')) + torch.as_tensor(shift[split], device='cuda')
            scores[split + '_PD'] = float(row_pd(pred, truth[split]).mean())
    finally:
        model.log_temperature.copy_(saved)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    j.stage.d.PRESERVE_QUERY_CORE = True
    j.c.base.seed_all(123460)
    graph_path = args.assets / 'activity_graph.npz'
    receipt = json.loads((args.assets / 'graph_receipt.json').read_text())
    assert sha(graph_path) == receipt['graph_sha256']
    graph = np.load(graph_path, allow_pickle=False)
    ctx, _, fit, ep, keys, shift, _ = j.context(j.ASSETS)
    ctx = dict(ctx, graph={s: prepare(ep, ep.roots[s]) for s in j.x.SPLITS})
    all_roots = np.concatenate([graph['nodes_' + s] for s in j.x.SPLITS])
    active_nodes = np.unique(np.concatenate([graph[r + '_edges'][0] for r in RELATIONS]))
    selected = np.flatnonzero(np.isin(all_roots, active_nodes))
    bank, paths, _ = features(graph, torch.as_tensor(all_roots[selected], device='cuda'), False)
    original_roots = torch.cat([ep.roots[s] for s in j.x.SPLITS])
    root_to_activity = torch.full((len(ep.row),), len(selected), dtype=torch.long, device='cuda')
    root_to_activity[original_roots[torch.as_tensor(selected, device='cuda')]] = torch.arange(len(selected), device='cuda')
    for s in j.x.SPLITS:
        assert np.array_equal(graph['perts_' + s], ctx['perts'][s])
    truth = {s: torch.as_tensor(j.c.load(j.r.SOURCE / 'truth' / f'{s}.npz')['historical'], device='cuda') for s in ('tune', 'hold')}
    baseline_dir = ROOT / 'direct_mil_joint_hetero/36659796544-1/hetero/s123460'
    saved = torch.load(baseline_dir / 'model.pt', map_location='cuda', weights_only=True)
    result = dict(protocol='Matched 3-step joint integration check from hetero epoch16. All previously trainable backbone/student/scorer parameters remain trainable. Activity features enter the same student input layer, then its shared nonlinear layers and donor retrieval head. Existing full response objective and teacher term unchanged. No frozen-backbone residual targets or separate correction head. No TUNE/HOLD training or selection.',
        graph_sha256=receipt['graph_sha256'], script_sha256=sha(Path(__file__)),
        checkpoint_sha256=sha(baseline_dir / 'model.pt'), paths=['->'.join(p) for p in paths],
        activity_representation=dict(nodes=len(graph['hgnc_ids']), output_positions=len(graph['output_nodes']), paths=len(paths),
            mixing='Learned convex mixture of 20 directed path responses plus null; full 5000-position activity vector enters student input.',
            initial_input_weights='zero; initial query equals successful checkpoint; route gradients open after the input projection updates'),
        arms={}, status='in_progress')
    output = args.assets / 'joint_activity_probe.json'
    write = lambda: output.write_text(json.dumps(result, indent=2) + '\n')
    batches = None
    for enabled, label in [(False, 'hetero_continuation'), (True, 'joint_activity')]:
        model, cfg = j.model_for(123460, 'hetero', fit, ep, 64)
        model.load_state_dict(saved['state_dict'], strict=True)
        opt = j.optimizer(model, cfg)
        opt.load_state_dict(copy.deepcopy(saved['optimizer']))
        original_parameters = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        JointActivityCore.attach(model.core, bank, root_to_activity, enabled)
        if enabled:
            opt.add_param_group(dict(params=[model.core.activity_input.weight, model.core.activity_routes],
                                     lr=.0003, multiplier=1., weight_decay=1e-4))
        actual = [id(p) for group in opt.param_groups for p in group['params'] if p.requires_grad]
        expected = [id(p) for p in model.parameters() if p.requires_grad]
        assert len(actual) == len(set(actual)) and set(actual) == set(expected)
        for group in opt.param_groups:
            group['lr'] = .0003 * group['multiplier']
        if batches is None:
            order = torch.randperm(len(keys), device='cuda', generator=torch.Generator(device='cuda').manual_seed(142161))
            gen = torch.Generator(device='cuda').manual_seed(142331)
            batches = [(order[i * 128:(i + 1) * 128], None) for i in range(3)]
            batches = [(idx, j.r.hide_for(ep, idx, gen, cfg)) for idx, _ in batches]
            prepared = PreparedEpisodes(ep, batches)
        model.eval()
        test_idx = batches[0][0][:16]
        desc = prepare(ep, ep.roots['fit'][test_idx])
        with torch.no_grad():
            initial_query = model.query(ctx['student_features']['fit'][test_idx], desc)
        if not enabled:
            reference_query = initial_query.clone()
        else:
            torch.testing.assert_close(initial_query, reference_query, rtol=0, atol=0)
        torch.cuda.manual_seed(343434)
        initial_score = evaluate(model, ctx, keys, shift, truth)
        assert abs(initial_score['tune_PD'] - .6625077597087649) < 2e-7
        assert abs(initial_score['hold_PD'] - .6188527202431726) < 2e-7
        trace = []
        result['arms'][label] = dict(initial=initial_score, steps=trace)
        write()
        for step, (idx, hidden) in enumerate(batches):
            model.train()
            total, parts, _, _ = j.r.objective(model, ctx, fit, keys, idx, prepared, hidden, cfg)
            opt.zero_grad(set_to_none=True)
            total.backward()
            def grad_norm(parameters):
                return float(torch.stack([p.grad.detach().square().sum() for p in parameters if p.grad is not None]).sum().sqrt())
            row = dict(step=step + 1, losses={k: float(v.detach()) for k, v in parts.items()},
                student_gradient=grad_norm(model.core.student.parameters()),
                hetero_graph_gradient=grad_norm(model.core.layers.parameters()),
                scorer_gradient=float(model.matrix.grad.norm()))
            if enabled:
                row.update(activity_input_gradient=float(model.core.activity_input.weight.grad.norm()),
                           activity_route_gradient=float(model.core.activity_routes.grad.norm()))
            row['total_gradient'] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True))
            opt.step()
            model.core.constrain()
            trace.append(row)
            write()
            print('STEP', label, json.dumps(row), flush=True)
            del total, parts
        result['arms'][label]['after'] = evaluate(model, ctx, keys, shift, truth)
        result['arms'][label]['shared_parameter_update_norm'] = float(torch.stack([
            (p.detach() - original_parameters[name]).square().sum()
            for name, p in model.named_parameters() if name in original_parameters]).sum().sqrt())
        if enabled:
            assert trace[0]['activity_input_gradient'] > 0
            assert any(row['activity_route_gradient'] > 0 for row in trace[1:])
            assert all(row['student_gradient'] > 0 and row['hetero_graph_gradient'] > 0 and row['scorer_gradient'] > 0 for row in trace)
            result['arms'][label]['activity_route_weights'] = model.core.activity_routes.softmax(0).detach().cpu().tolist()
            result['arms'][label]['activity_input_weight_norm'] = float(model.core.activity_input.weight.norm())
            torch.save(dict(state_dict=j.stage.cpu(model.state_dict()), steps=3, graph_sha256=receipt['graph_sha256'],
                            role='integration_smoke_only'), args.assets / 'joint_activity_smoke.pt')
        write()
        del model, opt, original_parameters
    result['status'] = 'complete'
    result['seconds'] = time.perf_counter() - start
    result['interpretation'] = 'Gradient-flow and optimization integration check only; three warm-start steps cannot establish generalization or select an architecture.'
    write()
    print('COMPLETE', result['seconds'], json.dumps({name: arm['after'] for name, arm in result['arms'].items()}), flush=True)


if __name__ == '__main__':
    main()
