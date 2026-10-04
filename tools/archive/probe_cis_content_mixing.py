"""Isolate final-layer cis content from displacement of established messages."""
import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from probe_regulatory_checkpoint_reliance import j, rg, predict


def row_pd(pred, truth):
    p, y = pred.astype(np.float64), truth.astype(np.float64)
    p -= p.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    return (p*y).sum(1)/(np.linalg.norm(p, axis=1)*np.linalg.norm(y, axis=1)+1e-8)


def matched_permutation(degree, present, seed):
    # Exact cis degree and occupancy-relation presence, within each split.
    groups = defaultdict(list)
    for i in range(len(degree)):
        if present[i, 10]:
            groups[(int(degree[i]), bool(present[i, 9]))].append(i)
    rng = np.random.default_rng(seed)
    perm = np.arange(len(degree))
    for rows in groups.values():
        if len(rows) > 1:
            order = rng.permutation(rows)
            perm[order] = np.roll(order, 1)
    moved = perm != np.arange(len(degree))
    assert np.array_equal(np.sort(perm), np.arange(len(degree)))
    assert np.array_equal(degree[perm], degree)
    assert np.array_equal(present[perm, 9], present[:, 9])
    return perm, dict(moved=int(moved.sum()), eligible=int(present[:,10].sum()),
                     singleton_genes=sum(len(v) for v in groups.values() if len(v)==1))


@torch.no_grad()
def readout(model, ctx, keys, shift, split, graph):
    core = model.core
    identity = ctx['student_features'][split]
    hidden = core.student.body[0](identity) + core.graph_input(graph)
    for layer in list(core.student.body)[1:]:
        hidden = layer(hidden)
    query = F.normalize(core.student.weight(hidden).softmax(1) * F.normalize(core.student.proto(hidden), dim=1), dim=1)
    saved = model.log_temperature.detach().clone()
    try:
        model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
        coeff, _ = model.retrieve(query, identity, ctx['student_features']['fit'], keys, ctx['memory'])
    finally:
        model.log_temperature.copy_(saved)
    return np.asarray(j.a.POLICY['response_gain'] * (coeff.cpu().numpy() @ ctx['decoder'].T) + shift[split], np.float32)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    root = Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_regulatory_graph')
    args.assets = root/'36673106677-1/regulatory_assets'
    args.architecture, args.execution, args.chunk = 'typed', 'reference', 64
    j.stage.d.PRESERVE_QUERY_CORE = True
    torch.backends.mha.set_fastpath_enabled(False)
    j.c.base.seed_all(123460)
    ctx, _, fit, ep, keys, shift, _ = rg.setup(args)
    degree = np.bincount(ep.regulatory['edge_genes'], minlength=ep.gene_count)
    truth = {s:j.c.load(j.r.SOURCE/'truth'/f'{s}.npz') for s in ('tune','hold')}
    for s in truth:
        np.testing.assert_array_equal(truth[s]['perts'], ctx['perts'][s])
    seeds = [20260930, 20260931, 20260932]
    out = dict(checkpoint_only=True, shuffle_seeds=seeds, models={},
        protocol=dict(layer='Second/final graph layer at gene roots only; preceding computation is cached unchanged.',
            zero='G_zero = G - blend * w_cis * m_cis; all original mixing weights retained.',
            restore='G_restore = G_zero + blend * w_cis * E; E is the normalized mixture of the eight established gene relations. Occupancy weights and self blend retained.',
            shuffle='G_shuffle = G_zero + blend * w_cis * permuted(m_cis); receiver weights retained. Permute within split, exact cis degree and occupancy-presence strata; singleton strata stay fixed.',
            readout='Unchanged calibrated temperature0.975 / response_gain2 / ridge100; no fitting or selection.'),
        source_sha256=j.c.base.sha(Path(__file__)), asset_receipt_sha256=j.c.base.sha(args.assets/'asset_receipt.json'))
    common_permutations = {}
    for label, run, gate in [('learned','36673106677-1','learned'),('unit','36681002022-1','unit')]:
        folder = root/run/'regulatory/s123460'
        model, _ = rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=1.,initial_regulatory_share=.05,cis_gate=gate)
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=True)['state_dict'],strict=True)
        model.eval()
        before = j.state_hash(model.state_dict().items())
        captured = []

        def capture(module, inputs, output):
            graph, details = output
            captured.append(dict(graph=graph, **{k:details[k] for k in ('message','contribution','relation_weight','present')}))

        hook = model.core.layers[1].register_forward_hook(capture)
        try:
            baseline = predict(model,ctx,keys,shift)
        finally:
            hook.remove()
        cache = {k:torch.cat([v[k] for v in captured]) for k in captured[0]}
        assert len(cache['graph']) == sum(len(ctx['perts'][s]) for s in ('tune','hold'))
        record = dict(checkpoint_sha256=j.c.base.sha(folder/'model.pt'), cis_gate=gate, results={}, reconstruction={}, message_statistics={},shuffle={})
        offset = 0
        for split in ('tune','hold'):
            n = len(ctx['perts'][split])
            c = {k:v[offset:offset+n] for k,v in cache.items()}
            offset += n
            archived = j.c.load(folder/f'{split}.npz')
            np.testing.assert_array_equal(archived['perts'],ctx['perts'][split])
            np.testing.assert_allclose(baseline[split],archived['gene_delta'],rtol=5e-4,atol=5e-6)
            reconstructed = readout(model,ctx,keys,shift,split,c['graph'])
            np.testing.assert_array_equal(reconstructed,baseline[split])
            record['reconstruction'][split] = dict(cached_head_replay_exact=True,archived_prediction_max_abs=float(np.max(np.abs(reconstructed-archived['gene_delta']))))
            present, weights = c['present'], c['relation_weight']
            blend = model.core.layers[1].mix_logit.sigmoid() * present.any(1,keepdim=True)
            cis_weight = weights[:,10:11]
            established_weight = weights[:,:8].sum(1,keepdim=True)
            assert bool((established_weight[cis_weight>0] > 0).all())
            established = c['contribution'][:,:8].sum(1)/established_weight.clamp_min(1e-20)
            zero = c['graph'] - blend*c['contribution'][:,10]
            restore = zero + blend*cis_weight*established
            # The restored established mass equals its original mass plus cis mass.
            restored_weights = weights[:,:8] * (1+cis_weight/established_weight.clamp_min(1e-20))
            torch.testing.assert_close(restored_weights.sum(1,keepdim=True),established_weight+cis_weight)
            control_graphs = dict(real=c['graph'],zero_cis_fixed_weights=zero,restore_established_weight=restore)
            active = present[:,10]
            cos = F.cosine_similarity(c['message'][active,10],established[active],dim=1)
            record['message_statistics'][split] = dict(cis_roots=int(active.sum()),cis_weight_mean=float(cis_weight.mean()),
                cis_to_established_cosine_mean=float(cos.mean()),cis_to_established_cosine_median=float(cos.median()),
                cis_contribution_rms=float(c['contribution'][:,10].square().mean().sqrt()))
            local_degree = degree[ep.roots[split].cpu().numpy()]
            record['shuffle'][split] = {}
            for seed in seeds:
                perm, meta = matched_permutation(local_degree,present.cpu().numpy(),seed)
                key = (split,seed)
                if key in common_permutations:np.testing.assert_array_equal(perm,common_permutations[key])
                common_permutations[key] = perm
                perm = torch.as_tensor(perm,device='cuda')
                control_graphs[f'shuffle_{seed}'] = zero + blend*cis_weight*c['message'][perm,10]
                record['shuffle'][split][str(seed)] = meta
            base_pd = row_pd(baseline[split],truth[split]['historical'])
            for case, graph in control_graphs.items():
                pred = reconstructed if case=='real' else readout(model,ctx,keys,shift,split,graph)
                values = row_pd(pred,truth[split]['historical'])
                delta = values-base_pd
                rank = np.argsort(delta)
                record['results'].setdefault(case,{})[split] = dict(PD=float(values.mean()),delta_PD=float(delta.mean()),
                    per_pert_PD=values.tolist(),per_pert_delta=delta.tolist(),
                    largest_improvements=[dict(pert=str(ctx['perts'][split][i]),delta_PD=float(delta[i])) for i in rank[-5:][::-1]])
            shuffled = np.asarray([record['results'][f'shuffle_{s}'][split]['PD'] for s in seeds])
            record['results'].setdefault('shuffle_summary',{})[split] = dict(PD_mean=float(shuffled.mean()),PD_min=float(shuffled.min()),PD_max=float(shuffled.max()),delta_PD_mean=float(shuffled.mean()-base_pd.mean()))
        assert j.state_hash(model.state_dict().items()) == before
        record['parameters_unchanged'] = True
        out['models'][label] = record
        print(label,json.dumps({case:{s:{k:v for k,v in r.items() if k in ('PD','delta_PD','PD_mean','PD_min','PD_max','delta_PD_mean')} for s,r in splits.items()} for case,splits in record['results'].items()}),flush=True)
        out['seconds'] = time.perf_counter()-started
        j.c.write(args.out/'cis_content_mixing.json',out)
        del model,cache,captured
        gc.collect()
        torch.cuda.empty_cache()
    out['complete'] = True
    out['seconds'] = time.perf_counter()-started
    j.c.write(args.out/'cis_content_mixing.json',out)
    print('COMPLETE',out['seconds'],flush=True)


if __name__ == '__main__':main()
