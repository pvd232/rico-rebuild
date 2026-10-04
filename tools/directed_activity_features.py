"""CUDA activity propagation features and a degree-preserving graph null."""
import numpy as np
import torch

RELATIONS = ('curated_signed', 'curated_unsigned', 'ag_proximal', 'ag_distal')


def degree_shuffle(edges, seed, n, strata=None):
    """Directed double-edge swaps preserve every node's in/out degree exactly."""
    rng = np.random.default_rng(seed)
    a, b = edges.copy()
    present = set((a * n + b).tolist())
    accepted = 0
    groups = [np.arange(len(a))] if strata is None else [np.flatnonzero(strata == x) for x in np.unique(strata)]
    pairs = np.concatenate([g[rng.integers(len(g), size=(2 * len(g), 2))] for g in groups if len(g)])
    for i, j in pairs:
        u, v, x, y = int(a[i]), int(b[i]), int(a[j]), int(b[j])
        if u == x or v == y or u == y or x == v:
            continue
        if u * n + y in present or x * n + v in present:
            continue
        present.remove(u * n + v)
        present.remove(x * n + y)
        present.add(u * n + y)
        present.add(x * n + v)
        b[i], b[j] = y, v
        accepted += 1
    assert np.array_equal(np.bincount(b, minlength=n), np.bincount(edges[1], minlength=n))
    assert np.array_equal(a, edges[0]) and (a != b).all() and len(present) == len(a)
    for g in groups:
        assert np.array_equal(np.bincount(b[g], minlength=n), np.bincount(edges[1, g], minlength=n))
    return np.stack((a, b)), dict(seed=seed, accepted_swaps=accepted, edges=len(a),
                                unchanged_edge_fraction=len(present & set((edges[0] * n + edges[1]).tolist())) / len(a))


def row_pd(pred, truth):
    p, t = pred.double(), truth.double()
    p = p - p.mean(-1, keepdim=True)
    t = t - t.mean(-1, keepdim=True)
    return (p * t).sum(-1) / (p.norm(dim=-1) * t.norm(dim=-1) + 1e-8)


@torch.no_grad()
def features(graph, roots, shuffled):
    if 'signaling_signed_edges' in graph:
        return typed_features(graph, roots, shuffled)
    n = len(graph['hgnc_ids'])
    q = len(roots)
    matrices, shuffle_receipts = [], {}
    for i, name in enumerate(RELATIONS):
        edges, weights = graph[name + '_edges'], graph[name + '_weights']
        if shuffled:
            edges, shuffle_receipts[name] = degree_shuffle(edges, 932031 + i, n)
        a, b = torch.as_tensor(edges, device='cuda')
        w = torch.as_tensor(weights, device='cuda')
        incoming = torch.zeros(n, device='cuda').scatter_add_(0, b, w.abs())
        w = w / (1 + incoming[b])  # explicit null contribution of unit weight
        matrices.append(torch.sparse_coo_tensor(torch.stack((b, a)), w, (n, n)).coalesce().to_sparse_csr())
    state = torch.zeros((n, q), device='cuda')
    state[roots, torch.arange(q, device='cuda')] = -1.
    output = torch.as_tensor(graph['output_nodes'], device='cuda')
    mask = roots[:, None] != output[None, :]
    first = [torch.sparse.mm(matrix, state) for matrix in matrices]
    values = [value[output].T * mask for value in first]
    paths = [(name,) for name in RELATIONS]
    for i, value in enumerate(first):
        for j, matrix in enumerate(matrices):
            values.append(torch.sparse.mm(matrix, value)[output].T * mask)
            paths.append((RELATIONS[i], RELATIONS[j]))
    result = torch.stack(values)
    assert torch.isfinite(result).all()
    return result, paths, shuffle_receipts


@torch.no_grad()
def typed_features(graph, roots, shuffled):
    """Activity signaling precedes a terminal expression edge; no RNA feedback."""
    n, q = len(graph['hgnc_ids']), len(roots)
    matrices, receipts = {}, {}
    is_complex = np.char.startswith(graph['hgnc_ids'], 'COMPLEX:')
    is_output = np.isin(np.arange(n), graph['output_nodes'])
    for i, name in enumerate(graph['relation_names']):
        edges, weights = graph[name + '_edges'], graph[name + '_weights']
        if shuffled and name != 'complex_dependency':
            strata = (weights > 0).astype(int) + 2 * is_complex[edges[0]] + 4 * is_complex[edges[1]] + 8 * is_output[edges[1]]
            edges, receipts[str(name)] = degree_shuffle(edges, 932031 + i, n, strata)
        a, b = torch.as_tensor(edges, device='cuda')
        w = torch.as_tensor(weights, device='cuda')
        if name != 'complex_dependency':
            incoming = torch.zeros(n, device='cuda').scatter_add_(0, b, w.abs())
            w = w / (1 + incoming[b])
        matrices[str(name)] = torch.sparse_coo_tensor(torch.stack((b, a)), w, (n, n)).coalesce().to_sparse_csr()
    state = torch.zeros((n, q), device='cuda')
    state[roots, torch.arange(q, device='cuda')] = -1.
    output = torch.as_tensor(graph['output_nodes'], device='cuda')
    mask = roots[:, None] != output[None, :]
    values, paths = [], []
    for hop in range(4):
        dependency = torch.sparse.mm(matrices['complex_dependency'], state)
        for name in RELATIONS:
            values.append(torch.sparse.mm(matrices[name], state)[output].T * mask)
            paths.append((f'signaling_{hop}', name))
        for name in RELATIONS[:2]:
            values.append(torch.sparse.mm(matrices[name], dependency)[output].T * mask)
            paths.append((f'signaling_{hop}', 'complex_dependency', name))
        if hop < 3:
            state = torch.sparse.mm(matrices['signaling_signed'], state + dependency)
    result = torch.stack(values)
    assert torch.isfinite(result).all()
    return result, paths, receipts
