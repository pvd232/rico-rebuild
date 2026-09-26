"""Attach versioned public inputs to AdaPert v1 without altering earlier caches.

The attached PDF specifies GenePT in Appendix A.3 and unadjusted p<.05 in
Eq.14. Welch's test, batch-matched basal inputs and the Huber proportionality
constant remain explicit reconstruction choices. No response from validation
or test enters the DEG labels or Huber calibration.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats
from tools.paper_reproduction.native_data import ArrayReader, pack_dataset, save_json, sha

GENEPT_MEMBER = 'GenePT_emebdding_v2/GenePT_gene_embedding_ada_text.pickle'
GENEPT_MD5 = '3f6ce4317e3a0091978ae5cb8fbf05a3'


def main_text_deg(pvalues: np.ndarray) -> np.ndarray:
    """Apply exactly Eq.14's p<.05 cutoff, without FDR or fold-change filtering."""
    return np.nan_to_num(pvalues, nan=1.0) < .05


def prepare_deg(train: dict, count: int):
    """Fit unadjusted Welch DEG sets and a single non-DEG noise scale on FIT cells."""
    genes = train['x'].shape[1]
    masks = np.zeros((count, genes), dtype=bool)
    controls = train['x'][train['node'] == count-1].numpy().astype(np.float64)
    if len(controls) < 2:
        raise ValueError('Missing individual FIT control cells')
    cmean, cstd = controls.mean(0), controls.std(0, ddof=1)
    noise_sum = noise_square = 0.0
    noise_n = 0
    counts = []
    for pert in train['node'].unique().tolist():
        if pert == count-1:
            continue
        rows = train['node'] == pert
        x = train['x'][rows].numpy().astype(np.float64)
        if len(x) < 2:
            raise ValueError('Insufficient cells for the declared Welch test')
        test = stats.ttest_ind_from_stats(x.mean(0), x.std(0, ddof=1), len(x),
                                          cmean, cstd, len(controls), equal_var=False)
        masks[pert] = main_text_deg(test.pvalue)
        counts.append(int(masks[pert].sum()))
        basal = train['controls'][train['control_index'][rows]].numpy()
        noise = (x-basal)[:, ~masks[pert]]
        noise_sum += noise.sum()
        noise_square += np.square(noise).sum()
        noise_n += noise.size
    if not noise_n:
        raise ValueError('No non-DEG effects for Huber calibration')
    delta = float(np.sqrt(max(noise_square/noise_n-(noise_sum/noise_n)**2, 1e-12)))
    return torch.from_numpy(masks), delta, {
        'source': 'attached v1 Eq.14', 'test_choice': 'Welch versus pooled FIT controls',
        'multiple_testing_correction': None, 'fold_change_filter': None,
        'threshold': .05, 'count_quantiles': np.quantile(counts,[0,.25,.5,.75,1]).tolist(),
        'huber_delta': delta, 'huber_proportionality_constant': 1.0,
        'huber_population': 'FIT non-DEG cell effects relative to matched batch control means'}


def genept(names: list[str], genes: list[str], root: Path):
    """Read the public NCBI/UniProt GenePT v2 Ada dictionary and report exact coverage."""
    archive = root/'GenePT_emebdding_v2.zip'
    digest = hashlib.md5()
    with archive.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2), b''):
            digest.update(chunk)
    if digest.hexdigest() != GENEPT_MD5:
        raise ValueError('GenePT v2 provider checksum mismatch')
    with zipfile.ZipFile(archive) as z:
        raw = ArrayReader(io.BytesIO(z.read(GENEPT_MEMBER))).load()
    values = {}
    for name, vector in raw.items():
        name = str(name)
        value = np.asarray(vector, np.float32).reshape(-1)
        if value.shape != (1536,) or not np.isfinite(value).all():
            raise ValueError('Invalid GenePT vector')
        if name in values and not np.array_equal(values[name], value):
            raise ValueError('Conflicting exact GenePT symbol')
        values[name] = value
    matrix = np.zeros((len(names), 1536), np.float32)
    missing = []
    for i, name in enumerate(names):
        if name == 'ctrl':
            continue
        if name in values:
            matrix[i] = values[name]
        else:
            missing.append(name)
    coverage = sum(g in values for g in genes)
    return torch.from_numpy(matrix), {
        'record': 'https://zenodo.org/records/10833191', 'member': GENEPT_MEMBER,
        'archive_sha256': sha(archive), 'dictionary_entries': len(raw),
        'paper_reported_dictionary_entries': 93800,
        'dictionary_count_matches_paper': len(raw)==93800,
        'HVG_coverage': coverage, 'paper_reported_HVG_coverage': 4790,
        'HVG_coverage_matches_paper': coverage==4790,
        'symbol_matching': 'Exact case-sensitive names; case-folding collides in 368 public entries',
        'width': 1536, 'missing': missing, 'missing_policy': 'Retain query with zero semantics',
        'status': 'Published source class matches Appendix A.3; exact author archive identity is unconfirmed'}


def prepare(root: Path, out: Path):
    """Preserve the author-released native split and build separate v1 training targets."""
    from gspp.data.datamodule import PertDataModule
    from gspp.data.graphmodule import GSPGraph
    from gspp import constants as cs
    cache = root/'adapert_v1_native_data.pt'
    if cache.exists():
        data = torch.load(cache, map_location='cpu', weights_only=False)
        if data['metadata']['schema'] != 'adapert-v1-inputs-1' or data['metadata'].get('builder_sha256') != sha(Path(__file__)):
            raise ValueError('Unexpected v1 input schema')
        save_json(out/'data_contract.json', data['metadata'])
        return data
    dm = PertDataModule(mode='baseline', task_type='K562_single_cell_line',
        match_cntr=True, avg_cntr=True, batch_size=64, embed_cntr=True, obsm_key='raw')
    dm.prepare_data(); dm.setup('fit')
    names = [dm.id2pert[i] for i in range(len(dm.pert2id)-1)] + ['ctrl']
    if len(set(names)) != len(names):
        raise ValueError('Duplicate perturbation symbols')
    mapping = {name:i for i,name in enumerate(names)}
    datasets = {s:pack_dataset(getattr(dm,s+'_data'),dm.id2pert,mapping)
                for s in ('train','val','test')}
    sets = {s:set(d['node'].tolist())-{len(names)-1} for s,d in datasets.items()}
    if sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test']:
        raise ValueError('Perturbation split overlap')
    genes = dm.adata.var_names.tolist()
    semantics, semantic_meta = genept(names, genes, root)
    semantic_meta['missing_by_split'] = {s:[names[i] for i in sorted(ids)
        if names[i] in semantic_meta['missing']] for s,ids in sets.items()}
    network = pd.read_parquet(cs.DATA_DIR/'graphs/string/v11.5.parquet')
    source_col = 'regulator' if 'regulator' in network else 'source'
    available = set(network[source_col])|set(network['target'])
    graph_names = [g for g in genes if g in available]
    hvg_ids = {g:i for i,g in enumerate(graph_names)}
    graph = GSPGraph(pert2id=hvg_ids,gene2id=hvg_ids,
        graph_cfg={'string':{'graph_type':'string','mode':'top_20','reduce2perts':True}})
    edge = graph.graph_dict['string'][0].long().cpu()
    deg, delta, deg_meta = prepare_deg(datasets['train'],len(names))
    cell_counts = {s:len(d['x']) for s,d in datasets.items()}
    if cell_counts != {'train':111770,'val':10918,'test':38475}:
        raise ValueError(f'Native cell counts differ from attached Table 4: {cell_counts}')
    if len(graph_names)!=4509 or edge.shape[1]!=89793:
        raise ValueError('STRING graph counts differ from attached Table 6')
    meta = {'schema':'adapert-v1-inputs-1','builder_sha256':sha(Path(__file__)),'surface':'released_K562_native_not_RICO',
        'attached_pdf_sha256':'a7b79ed73367493faa124ca967e1caced6a86ac3dce5036893043e74034198bd',
        'genes':genes,'graph_genes':graph_names,'cell_counts':cell_counts,
        'perturbations':{s:len(ids) for s,ids in sets.items()},
        'split_symbols':{s:[names[i] for i in sorted(ids)] for s,ids in sets.items()},
        'graph_nodes':len(graph_names),'edges':edge.shape[1],
        'unique_edges':torch.unique(edge,dim=1).shape[1],
        'graph_orientation':'source row0 -> destination row1; no added self loops in Eq.6',
        'semantics':semantic_meta,'deg':deg_meta,
        'source_sha256':{str(p):sha(p) for p in [root/'TxPert/cache/K562_single_cell_line/de_adata_test.h5ad',
            root/'TxPert/cache/K562_single_cell_line/splits/train_test_split.pkl',cs.DATA_DIR/'graphs/string/v11.5.parquet']},
        'RICO_target_eligible':False,'test_used_for_preprocessing':False,
        'exact_AdaPert_author_split_identity_established':False}
    global_control = torch.from_numpy(np.asarray(dm.control_data_train.X.mean(0)).reshape(-1)).float()
    data = {'datasets':datasets,'names':names,'semantics':semantics,'edge':edge,
        'deg':deg,'huber_delta':delta,'global_control':global_control,'metadata':meta}
    tmp=cache.with_suffix('.tmp'); torch.save(data,tmp); tmp.replace(cache)
    save_json(out/'data_contract.json',meta)
    print('V1_DATA_READY',json.dumps({k:v for k,v in meta.items() if k not in ('genes','graph_genes','split_symbols','semantics')}),flush=True)
    print('V1_GENEPT',json.dumps({k:v for k,v in semantic_meta.items() if k!='missing'}),flush=True)
    del dm
    torch.cuda.empty_cache()
    return data
