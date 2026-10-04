"""Pinned input assembly and outcome-independent joins for the final study."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch
from check_shared_mechanism_decoder import j
from rico.domain.regulatory_response_graph import RegulatoryEpisodes
from rico.domain.resident_regulatory_graph import ResidentRegulatoryEpisodes

ROOT = Path('/home/machina/rico-controlstate-stopping-experiment')
GRAPH = ROOT/'direct_mil_mechanisms/36715056818-1/mechanism_graph.npz'
REG = ROOT/'direct_mil_regulatory_graph/36673106677-1/regulatory_assets/regulatory_features.npz'
PROCESS = ROOT/'regulatory_activity_pilot/20260930_process'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for data in iter(lambda: f.read(4 << 20), b''): h.update(data)
    return h.hexdigest()


def protect_hold():
    """Fail before opening HOLD truth, including upstream provenance hashing."""
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes)):
            p = str(args[0]).replace('\\', '/')
            if '/truth/hold.' in p or '/mil_truth/hold.' in p:
                raise RuntimeError('Final ablation prohibits HOLD outcome access: ' + p)
    sys.addaudithook(audit)


def context_without_hold(out):
    old, x, r, c = j.old, j.x, j.r, j.c
    refs = {}
    for relative in ('inputs.npz', 'teacher_inputs.npz', 'graph.pt',
                     'active/identities/split_go_learned/metadata.json', 'truth/fit.npz'):
        x.cloud_file(r.SOURCE.parent, 'expanded/'+relative, refs, 'cloud_results.ref.json')
    ctx, fit, _, _ = x.load(r.SOURCE)
    graph = torch.load(x.cloud_file(old.SCREEN, 'interaction_graph.pt', refs, 'cloud_results.ref.json'),
                       map_location='cuda', weights_only=True)
    ctx['graph'] = graph['graph']
    assets = torch.load(out/'assets/relations.pt', map_location='cuda', weights_only=True)
    assert sha(out/'assets/relations.pt') == c.panel.read_json(out/'assets/asset_receipt.json')['relations_sha256']
    base = x.SplitEpisodeGraph(ctx, graph['family'], graph['nodes'], graph['values'])
    episodes = old.RelationEpisodes(base, assets)
    for s in x.SPLITS: ctx['graph'][s] = episodes.attach(ctx['graph'][s], assets['roots'][s])
    key_path = x.cloud_file(old.parent.PARENT, 'teacher_cell_farthest192/keys.npz', refs, 'cloud_results.ref.json')
    keys = x.tensor(c.load(key_path)['keys'])
    rel_path = old.authenticated(old.parent.PARENT/'FIT_reliability.npz',
        '0a39498f11739fc00a8953c3a16b7162bdb57db36040b84749bb97e12529af2c', refs)
    reliability = c.load(rel_path)
    fit['reliability'] = x.tensor(reliability['normalized_weight'])
    fit['reliability_raw'] = x.tensor(reliability['reliability'])
    fit['shift'] = x.tensor(ctx['shifts']['fit'])
    truth = c.load(r.SOURCE/'truth/fit.npz')
    np.testing.assert_array_equal(truth['perts'], ctx['perts']['fit'])
    fit['global_truth'] = x.tensor(truth['historical'].astype(np.float32))
    shift_path = x.cloud_file(r.CALIBRATED, 'shift_100.npz', refs, 'cloud_results.ref.json')
    return ctx, fit, episodes, assets, keys, c.load(shift_path), refs


def load_environment():
    protect_hold()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    j.stage.d.PRESERVE_QUERY_CORE = True
    j.c.base.seed_all(123460)
    assert sha(GRAPH) == 'bf5ea1c8aabe70df381d64f1ceb98a7dd94800a656db3b2ed3433e17d230abb5'
    assert sha(REG) == '77bccc5cabf62c6cf743988a0eb857c0983a9c94760f42e0f2dd0355cf8e9ff7'
    graph, regulatory = dict(np.load(GRAPH)), dict(np.load(REG))
    with patch.object(j.old, 'load_context', context_without_hold):
        ctx, _, fit, ep, keys, shift, refs = j.context(j.ASSETS)
    for k in ('profiles','element_profiles','measured','edge_features','availability',
              'occupancy_profiles','context_occupancy_profiles','region_log_length'):
        regulatory[k] = torch.as_tensor(regulatory[k], device='cuda')
    ep = ResidentRegulatoryEpisodes.from_episode(RegulatoryEpisodes(ep, regulatory), 64)
    ctx = dict(ctx, graph=ep.fixed_descriptors, input_references=refs)
    ctx['decoder'] = torch.as_tensor(ctx['decoder'], device='cuda')
    shift = {s: torch.as_tensor(v, device='cuda') for s, v in shift.items()}
    truth, offsets, offset = {}, {}, 0
    for s in j.x.SPLITS:
        np.testing.assert_array_equal(graph['perturbations'][graph['splits']==s], ctx['perts'][s])
        offsets[s] = offset; offset += len(ctx['perts'][s])
        if s == 'hold': continue
        t = j.c.load(j.r.SOURCE/'truth'/f'{s}.npz')
        np.testing.assert_array_equal(t['perts'], ctx['perts'][s])
        truth[s] = torch.as_tensor(t['historical'], device='cuda')
    return ({'graph_sha256': sha(GRAPH)}, graph, ctx, fit, ep, keys, shift, truth, offsets)


@torch.no_grad()
def regulatory_inputs(graph, model, seed):
    r = dict(np.load(REG)); axis = {str(g): i for i, g in enumerate(graph['output_hgnc'])}
    gene = np.array([axis.get(str(h), -1) for h in r['hgnc_ids']])
    target = gene[r['edge_genes']]
    keep = (target >= 0) & r['availability'][r['edge_regions']]
    ag_gene = torch.as_tensor(target[keep], device='cuda')
    ag_region = torch.as_tensor(r['edge_regions'][keep], device='cuda')
    count = torch.bincount(ag_gene, minlength=5000).float()
    encoded, _ = model.core.all_evidence()
    ag = encoded.new_zeros(5000, 64).index_add_(0, ag_gene, encoded[ag_region]) / count[:,None].clamp_min(1)
    fit_gene = np.isin(graph['output_hgnc'], graph['hgnc_ids'][graph['splits']=='fit'])
    selected = torch.as_tensor(fit_gene, device='cuda') & (count > 0)
    assert int(selected.sum()) > 0
    scale = ag[selected].square().mean().sqrt().clamp_min(1e-8)
    names = list(map(str, graph['output_relations']))
    wanted = ['curated_signed_positive','curated_signed_negative','curated_unsigned']
    source = sorted(set(np.concatenate([graph[f'output_{names.index(n)}_index'][0] for n in wanted]).tolist()))
    source_axis = {s:i for i,s in enumerate(source)}
    profile = np.zeros((5000, 3*len(source)), np.float32)
    for role, n in enumerate(wanted):
        k = names.index(n); ix = graph[f'output_{k}_index']; w = graph[f'output_{k}_weight']
        for s, g, v in zip(ix[0], ix[1], w): profile[g, role*len(source)+source_axis[int(s)]] += abs(v)
    degree = (profile != 0).sum(1)
    profile /= np.maximum(np.abs(profile).sum(1, keepdims=True), 1)
    availability = np.stack((count.cpu().numpy()>0, degree>0), 1)
    # Predetermined bins 0,1,2-3,4-7,..., jointly preserving both availability flags.
    agdeg = count.cpu().numpy().astype(int)
    bins = lambda v: np.floor(np.log2(np.maximum(v,1))).astype(int)
    strata = defaultdict(list)
    for i, (av, ad, td) in enumerate(zip(availability, bins(agdeg), bins(degree))):
        strata[(tuple(av), int(ad), int(td))].append(i)
    rng = np.random.default_rng(88103 + seed-123460); permutation = np.arange(5000)
    for rows in strata.values():
        if len(rows)>1:
            order = rng.permutation(rows); permutation[order] = np.roll(order,1)
    assert np.array_equal(availability, availability[permutation])
    informative = np.any(availability, 1)
    moved = (permutation != np.arange(5000)) & informative
    assert moved.sum() > 0 and int((count>0).sum()) > 0 and (degree>0).sum() > 0
    return dict(ag_gene=ag_gene, ag_region=ag_region, ag_count=count, ag_scale=scale,
        tf_profile=torch.as_tensor(profile,device='cuda'), availability=torch.as_tensor(availability,device='cuda').float(),
        context_permutation=torch.as_tensor(permutation,device='cuda')), dict(
        output_genes=5000, AG_covered=int((count>0).sum()), TF_covered=int((degree>0).sum()),
        AG_normalizer_FIT_genes=int(selected.sum()), TF_sources=len(source), TF_relations=wanted,
        AG_pool='Unweighted mean of pinned linked available cis regions; common trainable region encoder.',
        AG_scale=float(scale), TF_normalization='Per-output-gene L1 normalized unsigned evidence within distinct sign blocks.',
        permutation_seed=88103+seed-123460, informative_assignments=int(informative.sum()), moved_informative=int(moved.sum()),
        strata='Exact availability pair and separate floor(log2(max(degree,1))) AG/TF degree bins',
        AG_source_sha256=sha(REG), TF_source_sha256=sha(GRAPH))


def freeze_families(graph, out):
    paths = [PROCESS/n for n in ('processes.jsonl.gz','biopax_records.jsonl.gz','gene_process_assignments.jsonl.gz')]
    def rows(p):
        with gzip.open(p,'rt') as f: return list(map(json.loads,f))
    processes, records, assignments = [rows(p) for p in paths]
    records = {r['id']:r for r in records}; parents = defaultdict(set)
    for pid, r in records.items():
        if r.get('type') == 'Pathway':
            for child in r.get('refs',{}).get('pathwayComponent',[]): parents[child].add(pid)
    def tops(node, seen=frozenset()):
        if node in seen: return set()
        if not parents[node]: return {node} if records.get(node,{}).get('type') == 'Pathway' else set()
        return set().union(*(tops(p, seen|{node}) for p in parents[node]))
    family = {}
    for p in processes:
        roots = tops(p.get('biopax_id',''))
        labels = ['Reactome:'+r for r in sorted(roots)]
        if not labels: labels = [str(p.get('kind','unmapped'))]
        family[p['id']] = labels
    genes = defaultdict(set)
    for row in assignments: genes[row['gene']].update(family.get(row['process'], ['unmapped']))
    frozen = dict(source_hashes={str(p):sha(p) for p in paths}, outcome_files_read=[],
        definition='Pinned source kinds and all available BioPAX top-level pathway ancestors; overlapping memberships retained.',
        pathway_labels={k:records[k].get('label',records[k].get('displayName',k)) for k in records if records[k].get('type')=='Pathway'},
        identities=[dict(perturbation=str(p),hgnc_id=str(h),split=str(s),families=sorted(genes[str(h)]) or ['unmapped'])
                    for p,h,s in zip(graph['perturbations'],graph['hgnc_ids'],graph['splits'])])
    path = out/'frozen_families.json'; path.write_text(json.dumps(frozen,indent=2)+'\n')
    return sha(path)
