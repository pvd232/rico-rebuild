"""External-prior neighbor features for a fixed grouped-ridge identity estimator.

This is a feature/context ablation, not an end-to-end graph neural network.
No observed response enters adjacency, averaging, or input normalization.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def neighbor_means(raw: np.ndarray, adjacency: sp.csr_matrix) -> np.ndarray:
    """Average raw neighbor features once; isolated rows receive zero context."""
    if adjacency.shape != (len(raw), len(raw)) or not np.isfinite(raw).all():
        raise ValueError('invalid graph/feature axes')
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    normalized = sp.diags(1.0 / np.maximum(degree, 1.0)) @ adjacency
    return np.asarray(normalized @ raw, dtype=np.float32)


def normalize_context(support: np.ndarray, all_rows: np.ndarray,
                      source_order: tuple[str, ...], widths: dict[str, int]) -> tuple[dict, dict]:
    """FIT-only block RMS variance floor, matching the existing stabilization rule."""
    if sum(widths[n] for n in source_order) != support.shape[1]:
        raise ValueError('context widths do not cover the columns')
    if support.shape[1] != all_rows.shape[1] or len(support) < 2:
        raise ValueError('invalid context dimensions')
    mean = support.mean(0, keepdims=True)
    std = support.std(0, keepdims=True)
    scale = std.copy(); cursor = 0; blocks = []
    for name in source_order:
        end = cursor + widths[name]; local = std[0, cursor:end]
        rms = float(np.sqrt(np.mean(local.astype(np.float64)**2)))
        floor = max(1e-6, .01*rms) if rms > 0 else 1.0
        scale[0, cursor:end] = np.maximum(local, floor)
        blocks.append(dict(name=name, width=widths[name], rms_std=rms, floor=floor,
                           floored_columns=int(np.sum(local < floor))))
        cursor = end
    transformed = {key: ((x-mean)/scale).astype(np.float32)
                   for key, x in [('fit',support),('all',all_rows)]}
    if any(not np.isfinite(x).all() for x in transformed.values()):
        raise ValueError('nonfinite normalized context')
    return transformed, dict(mean=mean, std=std, scale=scale, blocks=blocks)


def rewire_degree_preserving(adjacency: sp.csr_matrix, split: np.ndarray,
                            seed: int = 81173, swaps_per_edge: int = 5) -> tuple[sp.csr_matrix, dict]:
    """Double-edge swaps preserve each named node's degree to each split.

Swaps stay within the six undirected split-pair blocks. This is one finite
rewiring chain, not a claim of independent uniform graph sampling or mixing.
No self-loops, duplicate edges, or node relabeling are introduced.
"""
    n = adjacency.shape[0]
    if adjacency.shape != (n,n) or len(split) != n or (adjacency != adjacency.T).nnz:
        raise ValueError('expected symmetric adjacency and node-aligned split labels')
    original = adjacency.toarray().astype(bool)
    if np.any(np.diag(original)):
        raise ValueError('self loops are not allowed')
    current = original.copy(); rng = np.random.default_rng(seed)
    u, v = np.where(np.triu(original, k=1)); block_reports = []
    levels = sorted(np.unique(split).tolist())
    for pos, a in enumerate(levels):
        for b in levels[pos:]:
            take = ((split[u] == a)&(split[v] == b)) | ((split[u] == b)&(split[v] == a))
            edges = np.stack((u[take],v[take]),axis=1).copy()
            if a != b:
                reverse = split[edges[:,0]] != a
                edges[reverse] = edges[reverse,::-1]
            m = len(edges); required = swaps_per_edge*m
            accepted = attempts = 0
            if m < 2:
                block_reports.append(dict(splits=[a,b],edges=m,accepted=0,attempts=0))
                continue
            # Bounded attempts; a failure cannot quietly downgrade the null.
            limit = max(100,required*100)
            while accepted < required and attempts < limit:
                i,j = rng.integers(m,size=2); attempts += 1
                if i == j: continue
                p,q = map(int,edges[i]); r,s = map(int,edges[j])
                if a == b and rng.integers(2): r,s = s,r
                if len({p,q,r,s}) != 4 or current[p,s] or current[r,q]: continue
                current[p,q]=current[q,p]=False; current[r,s]=current[s,r]=False
                current[p,s]=current[s,p]=True; current[r,q]=current[q,r]=True
                edges[i]=(p,s); edges[j]=(r,q); accepted += 1
            if accepted != required:
                raise RuntimeError('rewiring budget not achieved: '+str((a,b,accepted,required)))
            block_reports.append(dict(splits=[a,b],edges=m,accepted=accepted,attempts=attempts))
    if np.any(np.diag(current)) or not np.array_equal(current,current.T):
        raise AssertionError('invalid rewired simple graph')
    np.testing.assert_array_equal(original.sum(1),current.sum(1))
    for level in levels:
        np.testing.assert_array_equal(original[:,split==level].sum(1),current[:,split==level].sum(1))
    graph = sp.csr_matrix(current,dtype=np.float32); graph.sort_indices()
    info = dict(seed=seed,swaps_per_edge=swaps_per_edge,blocks=block_reports,
                original_edges=int(original.sum()//2),rewired_edges=graph.nnz//2,
                retained_edge_fraction=float((original&current).sum()/original.sum()),
                exact_per_node_degree=True,exact_per_node_split_degrees=True,
                simple_undirected=True,one_null_graph=True)
    return graph,info
