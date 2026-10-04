"""Frozen-checkpoint route, gate and modality screen; no optimization."""
import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from probe_regulatory_checkpoint_reliance import j, rg, predict
from rico.domain.resident_regulatory_graph import ResidentTypedRegulatoryCore


def row_pd(pred, truth):
    p, y = pred.astype(np.float64), truth.astype(np.float64)
    p -= p.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    return (p*y).sum(1)/(np.linalg.norm(p, axis=1)*np.linalg.norm(y, axis=1)+1e-8)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    root = Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_regulatory_graph')
    args.assets = root/'36673106677-1/regulatory_assets'
    args.architecture, args.execution, args.chunk = 'typed', 'reference', 64
    j.stage.d.PRESERVE_QUERY_CORE = True
    torch.backends.mha.set_fastpath_enabled(False)
    j.c.base.seed_all(123460)
    ctx, _, fit, ep, keys, shift, _ = rg.setup(args)
    a = ep.regulatory
    original = {k:a[k] for k in ('profiles', 'element_profiles', 'measured', 'occupancy_profiles', 'context_occupancy_profiles')}
    perm = torch.randperm(ep.region_count, device='cuda', generator=torch.Generator(device='cuda').manual_seed(20260930))
    mapping = json.loads((args.assets/'K562_binding_mapping.json').read_text())
    tracks = defaultdict(list)
    axis = {str(v):i for i,v in enumerate(a['hgnc_ids'])}
    categories = ['no_modification_label', 'CRISPR_insertion_label', 'stable_expression_label']
    for t in mapping['tracks']:
        if t['hgnc_id'] in axis:
            tracks[(axis[t['hgnc_id']], categories.index(t['assay_context_from_current_metadata']))].append(t['channel']+11)
    occ_regions = torch.as_tensor(a['occupancy_region'], device='cuda')

    def rebuild_binding():
        a['occupancy_profiles'] = original['occupancy_profiles'].clone()
        a['context_occupancy_profiles'] = original['context_occupancy_profiles'].clone()
        for (gene, cat), channels in tracks.items():
            rows = torch.as_tensor(np.flatnonzero(a['occupancy_gene'] == gene), device='cuda')
            regions = occ_regions[rows]
            channel = torch.as_tensor(channels, device='cuda')
            for dst, src in [('occupancy_profiles','element_profiles'), ('context_occupancy_profiles','profiles')]:
                a[dst][rows, cat*16:(cat+1)*16] = a[src][regions[:,None], channel[None,:]].mean(1)

    rebuild_binding()
    for k in ('occupancy_profiles', 'context_occupancy_profiles'):
        torch.testing.assert_close(a[k], original[k], rtol=1e-5, atol=2e-6)
    a.update(original)
    edges = pd.read_csv(args.assets/'region_gene_edges.tsv.gz', sep='\t')
    regions = pd.read_csv(args.assets/'regions.tsv.gz', sep='\t')
    np.testing.assert_array_equal(edges.gene, a['edge_genes'])
    np.testing.assert_array_equal(edges.region, a['edge_regions'])
    np.testing.assert_array_equal(regions.region, np.arange(ep.region_count))
    assert len(np.unique(a['hgnc_ids'])) == ep.gene_count
    assert len(np.unique(regions[['chr','start','end']].astype(str).agg(':'.join, axis=1))) == ep.region_count
    degree = np.bincount(a['edge_genes'], minlength=ep.gene_count) + np.bincount(a['occupancy_gene'], minlength=ep.gene_count)
    abc = np.bincount(a['edge_genes'], weights=edges.published_abc, minlength=ep.gene_count)
    measured = np.bincount(a['edge_genes'], weights=edges.measured_present, minlength=ep.gene_count)
    covered = np.bincount(a['edge_genes'], weights=a['availability'][torch.as_tensor(a['edge_regions'], device='cuda')].cpu().numpy(), minlength=ep.gene_count)
    families = j.r.family_definitions()
    tf = np.asarray([any('transcription factor' in v.lower() for v in families.get(str(n).upper(), [])) for n in a['names']])
    fit_roots = ep.roots['fit'].cpu().numpy()
    similarity = ep.similarity.clone()
    similarity[ep.roots['fit'], torch.arange(len(fit_roots), device='cuda')] = -torch.inf
    similarity = similarity.max(1).values.cpu().numpy()
    cut_degree = np.quantile(degree[fit_roots], [.25,.5,.75])
    cut_sim = np.quantile(similarity[fit_roots], [.25,.5,.75])
    info, truth = {}, {}
    for s in ('tune','hold'):
        roots = ep.roots[s].cpu().numpy()
        np.testing.assert_array_equal(a['names'][roots].astype(str), ctx['perts'][s].astype(str))
        truth[s] = j.c.load(j.r.SOURCE/'truth'/f'{s}.npz')
        np.testing.assert_array_equal(truth[s]['perts'], ctx['perts'][s])
        info[s] = [dict(pert=str(a['names'][r]), hgnc_id=str(a['hgnc_ids'][r]), TF=bool(tf[r]),
            AG_regulator=bool(r in a['occupancy_gene']), degree=int(degree[r]), ABC_edges=int(abc[r]),
            measured_edges=int(measured[r]), AG_covered_edges=int(covered[r]), similarity_to_FIT=float(similarity[r]),
            degree_quartile=int(np.searchsorted(cut_degree, degree[r], side='right'))+1,
            similarity_quartile=int(np.searchsorted(cut_sim, similarity[r], side='right'))+1) for r in roots]
    out = dict(seed=123460, shuffle_seed=20260930, checkpoint_only=True, models={}, perturbations=info,
        protocol=dict(gate_mean='Unweighted unique-pair mean within occupancy/cis relation families; forward/reverse share the same gate.',
            modality_shuffle='Same region permutation, paired element/context views; binding propagated consistently into regulator-specific occupancy inputs.',
            measured_shuffle='Four measured-region features; edge link features, length and availability stay fixed.',
            bins='Quartile thresholds from FIT only; repeated cutpoints can create empty bins.',
            TF_definition='HGNC family label contains transcription factor; AG regulator coverage reported separately.',
            similarity='Maximum cosine similarity in the graph existing Family64 donor space, self excluded for FIT.'),
        asset_audit=dict(gene_region_arrays_match_tables=True, region_ids_contiguous=True,
            coordinates_unique=True, HGNC_ids_unique=True, binding_reconstruction_matches=True,
            AG_available_fraction=float(a['availability'].float().mean()), TF_count=int(tf.sum()),
            connected_AG_regulators=int(len(np.unique(a['occupancy_gene'])))),
        asset_receipt_sha256=j.c.base.sha(args.assets/'asset_receipt.json'), script_sha256=j.c.base.sha(Path(__file__)))
    for name, run, weight in [('on','36673106677-1',1.), ('off','36673391364-1',0.)]:
        folder = root/run/'regulatory/s123460'
        model, _ = rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=weight,initial_regulatory_share=.05)
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=True)['state_dict'],strict=True)
        model.eval()
        original_gate = model.core.evidence_gates
        _, gates = ResidentTypedRegulatoryCore.all_evidence(model.core)
        offset = len(a['occupancy_gene'])
        constants = torch.cat((gates[:offset].mean().expand(offset), gates[offset:].mean().expand(len(gates)-offset)))
        record = dict(checkpoint_sha256=j.c.base.sha(folder/'model.pt'), gate_means=dict(occupancy=float(constants[0]),cis=float(constants[-1])), results={})
        base = predict(model,ctx,keys,shift)
        base_pd = {s:row_pd(base[s],truth[s]['historical']) for s in base}
        for s in base:
            np.testing.assert_array_equal(base[s],j.c.load(folder/f'{s}.npz')['gene_delta'])
        cases = ['real','occupancy_off','cis_off','all_regulatory_off','gates_one','gates_mean','shuffle_ATAC','shuffle_histone','shuffle_binding','shuffle_measured']
        for case in cases:
            a.update(original)
            model.core.active[8:] = [True]*4
            model.core.evidence_gates = original_gate
            if case in ('occupancy_off','all_regulatory_off'): model.core.active[8:10] = [False]*2
            if case in ('cis_off','all_regulatory_off'): model.core.active[10:12] = [False]*2
            if case.startswith('gates_'):
                replacement = torch.ones_like(gates) if case == 'gates_one' else constants
                model.core.evidence_gates = lambda *args, **kwargs: (replacement,{})
            if case.startswith('shuffle_'):
                modality = case[8:]
                if modality == 'measured': a['measured'] = original['measured'][perm]
                else:
                    span = {'ATAC':slice(0,1),'histone':slice(1,11),'binding':slice(11,None)}[modality]
                    for key in ('profiles','element_profiles'):
                        a[key] = original[key].clone()
                        a[key][:,span] = original[key][perm][:,span]
                    if modality == 'binding': rebuild_binding()
            pred = base if case == 'real' else predict(model,ctx,keys,shift)
            results = {}
            for s in pred:
                values = row_pd(pred[s],truth[s]['historical'])
                delta = values-base_pd[s]
                groups = {}
                for field in ('TF','AG_regulator','degree_quartile','similarity_quartile'):
                    for v in sorted(set(r[field] for r in info[s])):
                        mask = np.asarray([r[field] == v for r in info[s]])
                        groups[f'{field}={v}'] = dict(n=int(mask.sum()),PD=float(values[mask].mean()),delta_PD=float(delta[mask].mean()))
                changed = np.argsort(delta)
                results[s] = dict(PD=float(values.mean()),delta_PD=float(delta.mean()),groups=groups,
                    per_pert_PD=values.tolist(), per_pert_delta=delta.tolist(),
                    largest_improvements=[dict(info[s][i],delta_PD=float(delta[i])) for i in changed[-10:][::-1]],
                    largest_regressions=[dict(info[s][i],delta_PD=float(delta[i])) for i in changed[:10]])
            record['results'][case] = results
            print(name,case,json.dumps({s:{k:results[s][k] for k in ('PD','delta_PD')} for s in results}),flush=True)
        a.update(original)
        model.core.active[8:] = [True]*4
        model.core.evidence_gates = original_gate
        restored = predict(model,ctx,keys,shift)
        for s in base: np.testing.assert_array_equal(base[s],restored[s])
        record['replay_and_restoration_exact'] = True
        out['models'][name] = record
        out['seconds'] = time.perf_counter()-start
        j.c.write(args.out/'localization.json',out)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    out['complete'] = True
    out['seconds'] = time.perf_counter()-start
    j.c.write(args.out/'localization.json',out)
    print('COMPLETE',out['seconds'],flush=True)


if __name__ == '__main__': main()
