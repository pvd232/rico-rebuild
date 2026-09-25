"""Clean step-1500 benchmark contract, reused external graphs, original K562 tracks.

The old graph preparation is reused ONLY for external features/topology. Every
benchmark-side array is checked/replaced against the recovered clean capsule.
"""
from __future__ import annotations
import gc
import os
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from .io import sha, read, write, log, verify_cloud, publish

EXP = Path('/home/machina/rico-controlstate-stopping-experiment')
INCUMBENT = EXP / 'frozen_asymmetric_recovered/36151196787'
INCUMBENT_SHA = '0d7e85304cee1bec96f263e081f37319e0588aefc65c0dee57aea4db18f1bac7'
EXTERNAL = EXP / 'regulatory_upgrade/36130951444/data'
EXTERNAL_SHA = 'c166a61caafba14a7ce8756675275e662b692b9a60c68846273787f2db738902'
AG = EXP / 'regulatory_upgrade_alphagenome/36133408575/features'
AG_SHA = 'e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3'
MODALITIES = ('CHIP_TF', 'ATAC', 'CHIP_HISTONE', 'RNA_SEQ')
LEVELS = ('off', 'tf', 'multimodal')
SEEDS = (123457, 123458, 123459)


def validate_incumbent() -> dict:
    if sha(INCUMBENT / 'frozen.json') != INCUMBENT_SHA:
        raise ValueError('Recovered incumbent manifest changed')
    frozen = read(INCUMBENT / 'frozen.json')
    for rel, digest in frozen['artifact_sha256'].items():
        if sha(INCUMBENT / rel) != digest:
            raise ValueError('Recovered incumbent input changed: ' + rel)
    return frozen


def _prior_block(path: Path, ids: np.ndarray, fit: np.ndarray, out: Path) -> tuple[torch.Tensor, dict]:
    from sklearn.utils.extmath import randomized_svd
    with np.load(path, allow_pickle=False) as z:
        lookup = {str(g): i for i, g in enumerate(z['hgnc_ids'])}
        indices = np.array([lookup.get(str(g), -1) for g in ids])
        coverage = indices >= 0
        coverage[coverage] &= z['mask'][indices[coverage]].astype(bool)
        raw = np.zeros((len(ids), z['E'].shape[1]), np.float32)
        raw[coverage] = z['E'][indices[coverage]]
    selected = fit[coverage[fit]]
    if len(selected) < 2: raise ValueError('Insufficient covered FIT rows')
    x = raw[selected].astype(np.float64)
    mean = x.mean(0); sd = x.std(0)
    scale = np.maximum(sd, max(.01 * float(np.sqrt(np.mean(sd**2))), 1e-6))
    rank = min(64, len(selected) - 1, x.shape[1])
    _, _, vt = randomized_svd((x-mean)/scale, n_components=rank, random_state=123457, n_iter=5)
    pfit = ((x-mean)/scale) @ vt.T
    post = np.maximum(pfit.std(0), 1e-4)
    block = np.zeros((len(ids), 66), np.float32)
    block[coverage, :rank] = (((raw[coverage]-mean)/scale) @ vt.T) / post
    block[:, 64:] = coverage[:, None]
    np.savez_compressed(out, mean=mean, scale=scale, projection=vt, projection_scale=post,
                        fit_rows=selected, coverage=coverage)
    return torch.from_numpy(block), {'source_sha256': sha(path), 'shape': list(block.shape),
        'covered': int(coverage.sum()), 'fit_covered': len(selected), 'PCA_fit_only': True,
        'transform_sha256': sha(out)}


def _contexts(p: dict) -> None:
    # Build candidates from the ACTUAL capped operators, not an earlier unpruned
    # union. Every retained candidate has a root edge in at least one relation.
    n = len(p['ids']); graphs = []
    for t in p['operators']:
        t = t.coalesce(); ix = t.indices().numpy()
        graphs.append(sp.csr_matrix((t.values().numpy(), (ix[0], ix[1])), shape=(n,n)))
    union = sum((g + g.T for g in graphs[1:]), graphs[0] + graphs[0].T).tocsr()
    union.setdiag(0); union.eliminate_zeros(); union.sort_indices()
    rows = torch.cat([p['rows'][s] for s in ('fit','tune','hold')]).numpy()
    candidates = np.zeros((len(rows), 65), np.int64); valid = np.zeros_like(candidates, bool)
    rng = np.random.default_rng(81173)
    for i, row in enumerate(rows):
        neighbors = union.indices[union.indptr[row]:union.indptr[row+1]]
        if len(neighbors) > 64: neighbors = np.sort(rng.choice(neighbors, 64, replace=False))
        nodes = np.r_[row, neighbors]; candidates[i,:len(nodes)] = nodes
        candidates[i,len(nodes):] = row; valid[i,:len(nodes)] = True
    p['candidate_nodes'] = torch.from_numpy(candidates); p['candidate_valid'] = torch.from_numpy(valid)
    p['induced'] = []
    for graph in graphs:
        local = np.zeros((len(rows),65,65), np.float32)
        for i, nodes in enumerate(candidates):
            local[i] = graph[nodes][:,nodes].toarray() * valid[i,:,None] * valid[i,None,:]
        p['induced'].append(torch.from_numpy(local))


def prepare(out: Path) -> dict:
    if (out / 'prepared_receipt.json').exists():
        receipt = read(out / 'prepared_receipt.json')
        if sha(out / 'prepared.pt') != receipt['prepared_sha256']: raise ValueError('Prepared data changed')
        return receipt
    out.mkdir(parents=True, exist_ok=False)
    freeze = validate_incumbent()
    cloud = verify_cloud(INCUMBENT); write(out/'incumbent_cloud_verified.json', cloud)
    if sha(EXTERNAL/'prepared.pt') != EXTERNAL_SHA: raise ValueError('External graph tensor changed')
    ext = read(EXTERNAL/'prepared_receipt.json')
    for path, digest in ext['source_hashes'].items():
        if sha(path) != digest: raise ValueError('External source changed: ' + path)
    if ext['old_GRN_diffusion_used'] or ext['old_custom_GPU_PPI_SVD_used']:
        raise ValueError('Defective legacy graph preparation is ineligible')
    p = torch.load(EXTERNAL/'prepared.pt', map_location='cpu', weights_only=False)
    with np.load(INCUMBENT/'queries.npz', allow_pickle=False) as z:
        for s in ('fit','tune','hold'):
            np.testing.assert_array_equal(p['axes'][s], z['perts_'+s])
            np.testing.assert_array_equal(p['ids'][p['rows'][s].numpy()], z['hgnc_'+s])
        families = {s:z['family_'+s].copy() for s in ('fit','tune','hold')}
        controls = {s:z['control_'+s].copy() for s in ('tune','hold')}
    with np.load(INCUMBENT/'shared_mil/ctrl19_holdout.npz', allow_pickle=False) as z:
        controls['fit'] = (z['cluster_probability_fit'] @ z['cluster_decoder']).astype(np.float32)
    with np.load(INCUMBENT/'inference.npz', allow_pickle=False) as z:
        values = z['values'].copy(); response = (.25*z['key_fit'][:,64:128]).astype(np.float32)
        mean = z['family_mean'].copy(); scale = z['family_scale'].copy(); beta = z['shift_beta'].copy()
        np.testing.assert_array_equal(p['gene_ids'], z['gene_ids'])
    with np.load(INCUMBENT/'shared_mil/response_target_bundle.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(values, z['matched_delta_fit'])
        # Verify response supervision matches the incumbent and stays FIT only.
        p['fit_coefficient'] = torch.from_numpy(z['coefficient_targets_fit'].copy())
        p['tune_values'] = torch.from_numpy(z['matched_delta_tune'].copy())
        p['fit_shift_truth'] = torch.from_numpy(z['gene_shift_fit'].copy())
    p['controls'] = {s:torch.from_numpy(v) for s,v in controls.items()}
    p['fit_values'] = torch.from_numpy(values); p['fit_response'] = torch.from_numpy(response)
    p['clean_identity'] = torch.zeros((len(p['ids']),64), dtype=torch.float32)
    for s in families:
        p['clean_identity'][p['rows'][s]] = torch.from_numpy((1.4*(families[s]-mean)/scale).astype(np.float32))
        x = controls[s].astype(np.float64)
        shift = (np.c_[x, np.ones(len(x))] @ beta).astype(np.float32)
        p[s+'_shift'] = torch.from_numpy(shift)
    p['mean'] = torch.from_numpy(values.mean(0))
    sd = values.std(0); p['output_scale'] = torch.from_numpy(np.maximum(sd,max(float(np.sqrt(np.mean(sd**2)))*.1,1e-5)))
    scoring = read(INCUMBENT/'shift_contract.json')
    if sha(scoring['scoring_path']) != scoring['scoring_sha256']: raise ValueError('Scoring source changed')
    with np.load(scoring['scoring_path'], allow_pickle=False) as z:
        for s in ('fit','tune','hold'): np.testing.assert_array_equal(p['axes'][s],z['perts_'+s])
        np.testing.assert_array_equal(p['gene_ids'],z['response_gene_ids'])
        p['tune_truth'] = torch.from_numpy(z['global_delta_tune'].copy())
        p['fit_truth'] = torch.from_numpy(z['global_delta_fit'].copy())
        # global_delta_hold is deliberately not accessed by preparation.
    receipts = {}
    for name in ('ppi','grn'):
        path = INCUMBENT/'shared_mil'/f'{name}_prior.npz'
        block, receipt = _prior_block(path,p['ids'],p['rows']['fit'].numpy(),out/f'clean_{name}_pca.npz')
        p['blocks'].append(block);p['block_names'].append('clean_'+name);receipts[name]=receipt
    ag = read(AG/'bundle.json')
    if ag['source_sha256'] != AG_SHA or not ag['FIT_only_PCA']: raise ValueError('Unverified AlphaGenome source')
    for path,digest in ag['files'].items():
        if sha(AG/path) != digest: raise ValueError('AlphaGenome transform changed: '+path)
    schema = read(AG/'source_schema.json')
    if schema['biosample_id'] != 'EFO:0002067': raise ValueError('Not documented K562 tracks')
    with np.load(AG/'blocks.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],p['ids'])
        p['ag_blocks']={m:torch.from_numpy(z[m].copy()) for m in MODALITIES}
    p['induced'] = []; gc.collect(); _contexts(p)
    lookup = torch.full((len(p['ids']),),-1,dtype=torch.long)
    lookup[p['rows']['fit']] = torch.arange(len(p['rows']['fit'])); p['fit_lookup']=lookup
    p['benchmark_source_freeze']=INCUMBENT_SHA
    torch.save(p,out/'prepared.pt')
    write(out/'scoring_source.json',scoring)
    write(out/'external_source_receipt.json',ext);write(out/'alphagenome_bundle.json',ag)
    write(out/'alphagenome_source_schema.json',schema)
    write(out/'alphagenome_cloud.ref.json',read(AG/'cloud_snapshot.ref.json'))
    write(out/'external_cloud.ref.json',read(EXTERNAL/'cloud_snapshot.ref.json'))
    receipt={'schema':'rico.clean.architecture-sweep.data.v2','prepared_sha256':sha(out/'prepared.pt'),
        'incumbent_freeze':INCUMBENT_SHA,'incumbent_cloud':cloud,'clean_alignment':freeze['alignment'],
        'external_prepared_sha256':EXTERNAL_SHA,'external_features_and_graphs_only':True,
        'old_benchmark_control_and_shift_replaced':True,'HOLD_truth_opened':False,
        'clean_prior_blocks':receipts,'block_names':p['block_names'],
        'block_shapes':[list(x.shape) for x in p['blocks']], 'context_nodes':len(p['ids']),
        'regulators':len(p['regulator_ids']),'signed_output_edges':len(p['edge_tf']),
        'relation_names':p['relation_names'],'candidate_slots':65,'selection_root_is_always_connected':True,
        'alpha_source_sha256':AG_SHA,'alpha_modalities':list(MODALITIES),
        'alpha_biosample':schema['biosample_id'],'AlphaGenome_is_not_a_signed_GRN':True,
        'preprocessing':'reused verified FIT-only PCA; new clean-prior blocks use FIT-only PCA',
        'control_state_steps':1500,'response_key_scale':.2,'no_upstream_rebuild':True,
        'source_commit':os.environ.get('GITHUB_SHA')}
    write(out/'prepared_receipt.json',receipt);log('CLEAN_SWEEP_DATA_READY',receipt)
    return receipt


def load(path: Path, level: str, device: str='cuda') -> dict:
    receipt=read(path/'prepared_receipt.json')
    if sha(path/'prepared.pt')!=receipt['prepared_sha256']:raise ValueError('Data hash mismatch')
    if receipt['incumbent_freeze']!=INCUMBENT_SHA:raise ValueError('Wrong clean baseline')
    p=torch.load(path/'prepared.pt',map_location='cpu',weights_only=False)
    for modality in MODALITIES:
        block=p['ag_blocks'][modality].clone()
        if level=='off' or (level=='tf' and modality!='CHIP_TF'):block.zero_()
        p['blocks'].append(block);p['block_names'].append('ag_'+modality)
    del p['ag_blocks']
    for name,value in list(p.items()):
        if isinstance(value,torch.Tensor):p[name]=value.to(device)
        elif isinstance(value,list) and value and isinstance(value[0],torch.Tensor):p[name]=[v.to(device) for v in value]
        elif isinstance(value,dict) and value and all(isinstance(v,torch.Tensor) for v in value.values()):p[name]={k:v.to(device) for k,v in value.items()}
    return p
