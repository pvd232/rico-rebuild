"""Checkpoint-only measurement of activity-input use after a capped pilot."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from build_regulatory_activity_graph import sha
from directed_activity_features import features, row_pd
from probe_joint_regulatory_activity import prepare
from rico.domain.archive.joint_activity_input import JointActivityCore
from rico.experiments.archive import direct_mil_joint_hetero as j


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets', type=Path, required=True)
    args = p.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    j.stage.d.PRESERVE_QUERY_CORE = True
    graph = np.load(args.assets / 'activity_graph.npz')
    receipt = json.loads((args.assets / 'graph_receipt.json').read_text())
    assert sha(args.assets / 'activity_graph.npz') == receipt['graph_sha256']
    ctx, _, fit, ep, keys, shift, _ = j.context(j.ASSETS)
    ctx = dict(ctx, decoder=torch.as_tensor(ctx['decoder'], device='cuda'))
    shift = {s: torch.as_tensor(value, device='cuda') for s, value in shift.items()}
    roots = np.concatenate([graph['nodes_' + s] for s in j.x.SPLITS])
    active = np.unique(np.concatenate([graph[r + '_edges'][0] for r in graph['relation_names']]))
    selected = np.flatnonzero(np.isin(roots, active))
    bank, _, _ = features(graph, torch.as_tensor(roots[selected], device='cuda'), False)
    mapping = torch.full((len(ep.row),), len(selected), dtype=torch.long, device='cuda')
    mapping[torch.cat([ep.roots[s] for s in j.x.SPLITS])[torch.as_tensor(selected, device='cuda')]] = torch.arange(len(selected), device='cuda')
    model, _ = j.model_for(123460, 'hetero', fit, ep, 64)
    JointActivityCore.attach(model.core, bank, mapping, True)
    model.load_state_dict(torch.load(args.assets / 'joint_real.pt', map_location='cuda', weights_only=True)['state_dict'], strict=True)
    model.eval()
    model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
    activity = torch.einsum('k,kng->ng', model.core.activity_routes.softmax(0)[:-1], bank)
    contribution = model.core.activity_input(activity)
    present = activity.abs().amax(1) > 0
    result = dict(checkpoint_sha256=sha(args.assets / 'joint_real.pt'), script_sha256=sha(Path(__file__)),
                  input_contribution_norm_median=float(contribution[present].norm(dim=1).median()),
                  input_contribution_norm_max=float(contribution.norm(dim=1).max()), splits={})
    for s in ('tune', 'hold'):
        identity, desc = ctx['student_features'][s], prepare(ep, ep.roots[s])
        truth = torch.as_tensor(j.c.load(j.r.SOURCE / 'truth' / f'{s}.npz')['historical'], device='cuda')
        values = []
        for enabled in (True, False):
            model.core.activity_enabled = enabled
            query = model.query(identity, desc)
            coeff, _ = model.retrieve(query, identity, ctx['student_features']['fit'], keys, ctx['memory'])
            pred = 2 * (coeff @ torch.as_tensor(ctx['decoder'].T, device='cuda')) + torch.as_tensor(shift[s], device='cuda')
            values.append((query, pred, row_pd(pred, truth)))
        q, pred, score = values[0]
        q0, pred0, score0 = values[1]
        result['splits'][s] = dict(enabled_PD=float(score.mean()), disabled_PD=float(score0.mean()),
            PD_effect=float((score - score0).mean()), mean_query_l2_change=float((q - q0).norm(dim=1).mean()),
            max_query_l2_change=float((q - q0).norm(dim=1).max()), prediction_rms_change=float((pred - pred0).square().mean().sqrt()))
    result['seconds'] = time.perf_counter() - start
    (args.assets / 'activity_use.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
