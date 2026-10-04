"""Quick frozen-checkpoint ablations and FIT readout-gradient diagnostics."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_regulatory_graph as rg

j = rg.j


@torch.no_grad()
def predict(model, ctx, keys, shift):
    result = {}
    saved = model.log_temperature.detach().clone()
    try:
        model.log_temperature.add_(np.log(j.a.POLICY['temperature_multiplier']))
        for split in ('tune', 'hold'):
            identity = ctx['student_features'][split]
            query = model.query(identity, ctx['graph'][split])
            pred, _ = model.retrieve(query, identity, ctx['student_features']['fit'], keys, ctx['memory'])
            coeff = pred.cpu().numpy()
            result[split] = np.asarray(j.a.POLICY['response_gain'] * (coeff @ ctx['decoder'].T) + shift[split], np.float32)
    finally:
        model.log_temperature.copy_(saved)
    return result


def gradient_probe(model, ctx, fit, episode, keys, shift, cfg):
    # FIT only, inference donor policy: own response excluded, no random hiding
    # or identity augmentation. Change only the readout formula between losses.
    idx = torch.randperm(len(keys), device='cuda', generator=torch.Generator(device='cuda').manual_seed(132161))[:128]
    identity = ctx['student_features']['fit']
    query = model.query(identity[idx], episode.build(idx))
    similarity = model.embed(query, identity[idx]) @ model.embed(keys, identity).T
    losses = {}
    weight = fit['reliability'][idx]
    for label, factor, gain, shifts in (
        ('training_readout', 1., 1., fit['shift']),
        ('evaluated_readout', j.a.POLICY['temperature_multiplier'], j.a.POLICY['response_gain'], torch.as_tensor(shift['fit'], device='cuda')),
    ):
        logits = similarity / (model.log_temperature.exp() * factor)
        logits = logits.scatter(1, idx[:, None], -torch.inf)
        pred = logits.softmax(1) @ fit['memory']
        gene = gain * (pred @ fit['decoder'].T) + shifts[idx]
        error = 1 - j.r.row_pd(gene, fit['global_truth'][idx])
        losses[label] = cfg['gene_corr'] * (weight * error).mean()
        if label == 'evaluated_readout':
            losses['evaluated_metric'] = error.mean()
    losses['teacher_alignment_unit_weight'] = (weight * (1 - F.cosine_similarity(query, keys[idx].detach(), dim=1))).mean()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = rg.groups(named)
    gradients = {}
    for k, loss in losses.items():
        gradients[k] = torch.autograd.grad(loss, [p for _, p in named], retain_graph=True, allow_unused=True)
    result = dict(losses={k:float(v.detach()) for k,v in losses.items()},
                  norms={k:j.grad_stats(v, named, groups) for k,v in gradients.items()},
                  cosines={})
    groups['ALL'] = list(range(len(named)))
    for left, right in [('training_readout', 'evaluated_readout'),
                        ('teacher_alignment_unit_weight', 'evaluated_readout'),
                        ('teacher_alignment_unit_weight', 'evaluated_metric')]:
        result['cosines'][left + '__vs__' + right] = {g:j.cosine(gradients[left], gradients[right], ix) for g,ix in groups.items()}
    result['probe'] = dict(n=len(idx), indices=idx.cpu().tolist(), inference_donors=True,
                         evaluation_mode=True, random_hiding=False, identity_noise=False,
                         training_readout='gain1 / ridge10000 / temperature1',
                         evaluated_readout='gain2 / ridge100 / temperature0.975',
                         teacher_weight_in_training=cfg['alignment'])
    model.zero_grad(set_to_none=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path('/home/machina/rico-controlstate-stopping-experiment'))
    parser.add_argument('--chunk', type=int, default=64)
    args = parser.parse_args()
    started = time.perf_counter()
    reference = args.root / 'direct_mil_regulatory_graph/36673106677-1'
    args.assets = reference / 'regulatory_assets'
    args.architecture, args.execution = 'typed', 'reference'
    j.stage.d.PRESERVE_QUERY_CORE = True
    torch.backends.mha.set_fastpath_enabled(False)
    j.c.base.seed_all(123460)
    ctx, _, fit, ep, keys, shift, _ = rg.setup(args)
    truth = {s:j.c.load(j.r.SOURCE / 'truth' / f'{s}.npz') for s in ('tune', 'hold')}
    for s in truth:
        np.testing.assert_array_equal(truth[s]['perts'], ctx['perts'][s])
    source = ep.regulatory
    originals = {k:source[k] for k in ('profiles', 'element_profiles', 'occupancy_profiles', 'context_occupancy_profiles')}
    generator = torch.Generator(device='cuda').manual_seed(20260930)
    region_perm = torch.randperm(ep.region_count, generator=generator, device='cuda')
    # Shuffle occupancy evidence within regulator, preserving TF identity and
    # assay-availability marginals. Topology and measured cis evidence stay fixed.
    occupancy_perm = torch.arange(len(source['occupancy_gene']), device='cuda')
    for gene in np.unique(source['occupancy_gene']):
        rows = torch.as_tensor(np.flatnonzero(source['occupancy_gene'] == gene), device='cuda')
        occupancy_perm[rows] = rows[torch.randperm(len(rows), generator=generator, device='cuda')]

    def shuffle(binding_only=False):
        for k in ('profiles', 'element_profiles'):
            value = originals[k][region_perm]
            if binding_only:
                value = torch.cat((originals[k][:, :11], value[:, 11:]), 1)
            source[k] = value
        if not binding_only:
            for k in ('occupancy_profiles', 'context_occupancy_profiles'):
                source[k] = originals[k][occupancy_perm]

    def restore():
        source.update(originals)

    def score(pred, baseline=None):
        result = {}
        for s, value in pred.items():
            pd = j.c.panel.pearson_delta(value, truth[s]['historical'])
            result[s] = dict(PD=float(pd))
            if baseline is not None:
                result[s]['delta_PD'] = float(pd - j.c.panel.pearson_delta(baseline[s], truth[s]['historical']))
                result[s]['prediction_max_abs_change'] = float(np.max(np.abs(value - baseline[s])))
        return result

    output = dict(seed=123460, shuffle_seed=20260930, checkpoint_only=True,
        protocol='Fixed final epoch16 checkpoints, unchanged calibrated TUNE/HOLD readout; no fitting or selection.',
        interventions=dict(regulatory_relations_off='Disable all four regulatory relations in both layers; established relation weights renormalize.',
            all_AG_profiles_shuffled='Joint region permutation of element/context profiles; occupancy element/context bundles permuted within regulator. Topology, measured region evidence and cis features unchanged.',
            binding_branch_shuffled='Permute only the 306 binding channels, jointly across element/context, entering the 9792-to-32 region binding encoder. Occupancy gate inputs unchanged.',
            entire_graph_input_off='Zero the learned graph-to-student projection; identity and scorer unchanged.'),
        limitations=['A single permutation screens checkpoint reliance, not information sufficiency or retrained performance.',
                    'AG-derived occupancy topology is retained during evidence shuffling.',
                    'FIT gradient probe uses inference donor exclusion; only the readout formula changes.'],
        models={}, asset_receipt_sha256=j.c.base.sha(args.assets/'asset_receipt.json'),
        script_sha256=j.c.base.sha(Path(__file__)))
    specifications = [
        ('heterogeneous_baseline', args.root/'direct_mil_joint_hetero/36659796544-1/hetero/s123460', None),
        ('regulatory_distill_on', reference/'regulatory/s123460', 1.),
        ('regulatory_distill_off', args.root/'direct_mil_regulatory_graph/36673391364-1/regulatory/s123460', 0.),
    ]
    for name, folder, weight in specifications:
        restore()
        episode = ep.original if weight is None else ep
        model_ctx = dict(ctx, graph={s:episode.descriptor(episode.roots[s]) for s in j.x.SPLITS})
        if weight is None:
            model, cfg = j.model_for(123460, 'hetero', fit, episode, args.chunk)
        else:
            model, cfg = rg.model_for(123460, 'regulatory', fit, episode, args.chunk,
                architecture='typed', distillation_weight=weight, initial_regulatory_share=.05, execution='reference')
        checkpoint = torch.load(folder/'model.pt', map_location='cuda', weights_only=True)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        del checkpoint
        model.eval()
        base = predict(model, model_ctx, keys, shift)
        replay = {}
        for s, value in base.items():
            archived = j.c.load(folder/f'{s}.npz')['gene_delta']
            np.testing.assert_allclose(value, archived, rtol=5e-4, atol=5e-6)
            replay[s] = float(np.max(np.abs(value - archived)))
        record = dict(checkpoint=str(folder/'model.pt'), checkpoint_sha256=j.c.base.sha(folder/'model.pt'),
                      archived_result=json.loads((folder/'result.json').read_text()), replay_max_abs=replay,
                      real=score(base), interventions={})
        print('REAL', name, json.dumps(record['real']), flush=True)
        record['gradients'] = gradient_probe(model, model_ctx, fit, episode, keys, shift, cfg)
        print('GRADIENTS_DONE', name, flush=True)
        if weight is not None:
            model.core.active[8:] = [False] * 4
            record['interventions']['regulatory_relations_off'] = score(predict(model, model_ctx, keys, shift), base)
            model.core.active[8:] = [True] * 4
            for label, binding_only in [('all_AG_profiles_shuffled', False), ('binding_branch_shuffled', True)]:
                restore()
                shuffle(binding_only)
                record['interventions'][label] = score(predict(model, model_ctx, keys, shift), base)
            restore()
        else:
            projection = model.core.graph_input.weight.detach().clone()
            with torch.no_grad():
                model.core.graph_input.weight.zero_()
            record['interventions']['entire_graph_input_off'] = score(predict(model, model_ctx, keys, shift), base)
            with torch.no_grad():
                model.core.graph_input.weight.copy_(projection)
        restored = predict(model, model_ctx, keys, shift)
        for s in base:
            np.testing.assert_array_equal(base[s], restored[s])
        record['restoration_exact'] = True
        print('ABLATIONS', name, json.dumps(record['interventions']), flush=True)
        output['models'][name] = record
        output['seconds'] = time.perf_counter() - started
        j.c.write(args.out/'checkpoint_reliance.json', output)
        del model, base, restored
        gc.collect()
        torch.cuda.empty_cache()
    output['complete'] = True
    output['seconds'] = time.perf_counter() - started
    j.c.write(args.out/'checkpoint_reliance.json', output)
    print('COMPLETE', output['seconds'], flush=True)


if __name__ == '__main__':
    main()
