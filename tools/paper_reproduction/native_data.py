"""Prepare author-native K562 cells, train-only DEG targets and fixed graph inputs.

This is not the RICO data surface. GenePT is an explicit substitute for unspecified
AdaPert text embeddings; all replacements and missing symbols are recorded.
"""
from __future__ import annotations

import hashlib
import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from scipy import stats


def save_json(path: Path, value: dict) -> None:
    """Atomically write finite metadata without overwriting a completed run's evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path: Path) -> str:
    """Hash external assets using bounded memory."""
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


class ArrayReader(pickle.Unpickler):
    """Allow NumPy arrays only when decoding the public GenePT dictionary."""
    def find_class(self, module, name):
        allowed = {('numpy', 'ndarray'): np.ndarray, ('numpy', 'dtype'): np.dtype,
                   ('numpy.core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
                   ('numpy._core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
                   ('numpy.core.multiarray', 'scalar'): np.core.multiarray.scalar,
                   ('numpy._core.multiarray', 'scalar'): np.core.multiarray.scalar}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f'Unexpected serialized type {module}.{name}')
        return allowed[module, name]


def semantics_for(names: list[str], root: Path) -> tuple[torch.Tensor, dict]:
    """Acquire original public GenePT vectors; do not call a paid embedding service."""
    archive = root / 'data_embedding.zip'
    expected = 'eabb1f71dfb3580f5855ff0d3217c715'
    url = 'https://zenodo.org/records/10030426/files/data_embedding.zip?download=1'
    if not archive.exists():
        # Reuse a complete existing archive if its name and checksum match.
        candidate_root = Path('/home/machina/rico-controlstate-stopping-experiment')
        candidates = list(candidate_root.glob('**/data_embedding.zip'))
        for candidate in candidates:
            if hashlib.md5(candidate.read_bytes()).hexdigest() == expected:
                archive = candidate
                break
        else:
            partial = archive.with_suffix('.partial')
            with requests.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with partial.open('wb') as f:
                    for chunk in response.iter_content(8 * 1024**2):
                        f.write(chunk)
            partial.replace(archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != expected:
        raise ValueError('GenePT provider checksum differs')
    with zipfile.ZipFile(archive) as z:
        values = ArrayReader(io.BytesIO(z.read('data_embedding/GPT_3_5_gene_embeddings.pickle'))).load()
    normalized = {str(k).upper(): np.asarray(v, np.float32).reshape(-1) for k, v in values.items()}
    matrix = np.zeros((len(names), 1536), np.float32)
    missing = []
    for i, name in enumerate(names):
        value = normalized.get(name.upper())
        if name == 'ctrl':
            continue
        if value is None:
            missing.append(name)
        elif value.shape != (1536,) or not np.isfinite(value).all():
            raise ValueError(f'Invalid semantic vector: {name}')
        else:
            matrix[i] = value
    return torch.from_numpy(matrix), {'url': url, 'sha256': sha(archive), 'missing': missing,
        'normalization': 'none; author-provided vectors',
        'scope': 'GenePT ada-002 is a declared substitute, not recovered AdaPert-specific embeddings'}


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjustment within one perturbation's output-gene family."""
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1)
    return out


def pack_dataset(dataset, id2pert: dict, name_to_id: dict) -> dict:
    """Cache repeated matched-control means, keeping every individual response cell."""
    labels, control_rows, table, table_ids = [], [], [], {}
    for i, conditions in enumerate(dataset.pert_conditions):
        targets = [id2pert[int(p)] for p in conditions if p != 'ctrl' and int(p) >= 0]
        if len(targets) > 1:
            raise ValueError('This reproduction implements single-gene perturbations only')
        labels.append(name_to_id[targets[0] if targets else 'ctrl'])
        ct = dataset.treatment_cell_types.iloc[i]
        batch = dataset.treatment_cell_batches.iloc[i]
        key = (str(ct), str(batch))
        if key not in table_ids:
            indices = dataset.control_ct_batch_indices[ct][batch]
            if len(indices) == 0:
                raise ValueError(f'No matched controls for {key}')
            table_ids[key] = len(table)
            table.append(dataset.control_data[indices].mean(0).detach().cpu())
        control_rows.append(table_ids[key])
    x = dataset.pert_data.detach().cpu().float()
    controls = torch.stack(table).float()
    node = torch.tensor(labels, dtype=torch.long)
    control_idx = torch.tensor(control_rows, dtype=torch.long)
    # The control-cache optimization is checked against the original getter.
    for i in range(min(16, len(dataset))):
        torch.testing.assert_close(controls[control_idx[i]], dataset._get_control_data(i).cpu(), rtol=0, atol=0)
    pairs, inverse = torch.unique(torch.stack((node, control_idx), 1), dim=0, return_inverse=True)
    counts = torch.bincount(inverse, minlength=len(pairs))
    group_mean = torch.zeros(len(pairs), x.shape[1], dtype=torch.float64)
    group_mean.index_add_(0, inverse, x.double())
    group_mean /= counts[:, None]
    return {'x': x, 'node': node, 'control_index': control_idx, 'controls': controls,
            'group_node': pairs[:, 0], 'group_control': pairs[:, 1],
            'group_count': counts, 'group_truth': group_mean.float()}


def make_deg(train: dict, names: list[str]) -> tuple[torch.Tensor, float, dict]:
    """Use FIT cells only: Welch tests, within-perturbation FDR and absolute log2FC.

    This test is a declared choice: the main text says p<.05, while the appendix
    recommends FDR<.05 and |LFC|>.25. No validation/test DEG labels are consumed.
    """
    n, d = len(names), train['x'].shape[1]
    mask = np.zeros((n, d), bool)
    degrees = []
    pooled_sum, pooled_square, pooled_n = 0., 0., 0
    ctrl_id = n - 1
    all_control = train['x'][train['node'] == ctrl_id].numpy().astype(np.float64)
    if len(all_control) < 2:
        raise ValueError('Need individual native training control cells for DEG estimation')
    control_mean, control_var = all_control.mean(0), all_control.var(0, ddof=1)
    for p in torch.unique(train['node']).tolist():
        if p == ctrl_id:
            continue
        selected = train['node'] == p
        observed = train['x'][selected].numpy().astype(np.float64)
        size = len(observed)
        if size < 2:
            raise ValueError('Insufficient FIT cells for DEG estimation')
        mean, var = observed.mean(0), observed.var(0, ddof=1)
        test = stats.ttest_ind_from_stats(mean, np.sqrt(var), size, control_mean,
                                         np.sqrt(control_var), len(all_control), equal_var=False)
        pvalues = np.nan_to_num(test.pvalue, nan=1.)
        # Native values are log1p expression; approximate inverse-mean log2FC.
        lfc = np.log2((np.expm1(mean) + 1e-9) / (np.expm1(control_mean) + 1e-9))
        mask[p] = (bh_adjust(pvalues) < .05) & (np.abs(lfc) > .25)
        degrees.append(int(mask[p].sum()))
        baseline = train['controls'][train['control_index'][selected]].numpy()
        noise = (observed - baseline)[:, ~mask[p]]
        pooled_sum += noise.sum(); pooled_square += np.square(noise).sum(); pooled_n += noise.size
    delta = float(np.sqrt(max(pooled_square / pooled_n - (pooled_sum / pooled_n)**2, 1e-12)))
    return torch.from_numpy(mask), delta, {'test': 'Welch against pooled FIT controls',
        'threshold': 'BH FDR .05 and absolute approximate log2FC .25',
        'count_quantiles': np.quantile(degrees, [0, .25, .5, .75, 1]).tolist(),
        'huber_delta': delta, 'huber_source': 'pooled FIT non-DEG cell residual standard deviation',
        'label_source': 'FIT only; fixed native gene axis'}


def prepare(root: Path, out: Path) -> dict:
    """Build or load a separately identified native surface and author graph objects."""
    from gspp.data.datamodule import PertDataModule
    from gspp.data.graphmodule import GSPGraph
    from gspp import constants as cs
    cache = root / 'adapert_native_data.pt'
    if cache.exists():
        return torch.load(cache, map_location='cpu', weights_only=False)
    dm = PertDataModule(mode='baseline', task_type='K562_single_cell_line', match_cntr=True,
                        avg_cntr=True, batch_size=64, embed_cntr=True, obsm_key='raw')
    dm.prepare_data(); dm.setup('fit')
    names = [dm.id2pert[i] for i in range(len(dm.pert2id)-1)] + ['ctrl']
    if len(set(names)) != len(names):
        raise ValueError('Nonunique native perturbation axis')
    name_to_id = {n: i for i, n in enumerate(names)}
    datasets = {s: pack_dataset(getattr(dm, s + '_data'), dm.id2pert, name_to_id)
                for s in ('train', 'val', 'test')}
    train_set = set(datasets['train']['node'].tolist()) - {len(names)-1}
    val_set = set(datasets['val']['node'].tolist()) - {len(names)-1}
    test_set = set(datasets['test']['node'].tolist()) - {len(names)-1}
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError('Perturbation split overlap')
    semantic, semantic_meta = semantics_for(names, root)
    # Keep every missing-vector query, report it, and use its explicit zero vector.
    semantic_meta['missing_by_split'] = {s: [names[i] for i in sorted(ids)
        if names[i] in semantic_meta['missing']] for s, ids in
        [('train', train_set), ('val', val_set), ('test', test_set)]}
    network = pd.read_parquet(cs.DATA_DIR / 'graphs/string/v11.5.parquet')
    source_col = 'regulator' if 'regulator' in network else 'source'
    available = set(network[source_col]) | set(network['target'])
    graph_names = [n for n in dm.adata.var_names if n in available]
    hvg_ids = {n: i for i, n in enumerate(graph_names)}
    graph = GSPGraph(pert2id=hvg_ids, gene2id=hvg_ids, graph_cfg={
        'string': {'graph_type': 'string', 'mode': 'top_20', 'reduce2perts': True},
        'go': {'graph_type': 'go', 'mode': 'top_20', 'reduce2perts': True}})
    native_graph = GSPGraph(pert2id=dm.pert2id, gene2id=dm.gene2id,
        graph_cfg={'graph1': {'graph_type': 'string', 'mode': 'top_20', 'reduce2perts': True}})
    deg, delta, deg_meta = make_deg(datasets['train'], names)
    global_control = torch.from_numpy(np.asarray(dm.control_data_train.X.mean(0)).reshape(-1)).float()
    meta = {'surface': 'author_native_K562; not RICO', 'genes': dm.adata.var_names.tolist(),
            'cell_counts': {s: len(d['x']) for s, d in datasets.items()},
            'perturbations': {'train': len(train_set), 'val': len(val_set), 'test': len(test_set)},
            'graph_nodes': len(graph_names),
            'edges': {n: e[0].shape[1] for n, e in graph.graph_dict.items()},
            'semantics': semantic_meta, 'deg': deg_meta,
            'evaluation': 'mean per-perturbation correlation of aggregated expression deltas',
            'normalization': 'native author h5ad unchanged', 'control_cache_equality': '16 rows per split exact',
            'RICO_target_eligible': False}
    data = {'datasets': datasets, 'names': names, 'semantics': semantic,
            'graphs': graph.graph_dict, 'native_graphs': native_graph.graph_dict,
            'deg': deg, 'huber_delta': delta, 'global_control': global_control, 'metadata': meta}
    tmp = cache.with_suffix('.tmp'); torch.save(data, tmp); tmp.replace(cache)
    save_json(out / 'native_data_contract.json', meta)
    print('ADAPERT_NATIVE_DATA_READY', json.dumps({k:v for k,v in meta.items() if k not in ('genes','semantics')}), flush=True)
    return data
