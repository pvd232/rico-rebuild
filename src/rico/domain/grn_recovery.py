"""Versioned mechanical repair of regulatory diffusion, without source redesign.

Negative similarities are rejected, never hidden by a row-sum gate. Physical
edges and experimental response magnitudes remain separately supplied inputs.
Self loops on fully dangling rows are numerical policies, not biological edges.
"""
from __future__ import annotations

import numpy as np
import torch


def validate_adjacency(a: torch.Tensor) -> None:
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError('adjacency must be square')
    if not bool(torch.isfinite(a).all()) or bool((a < 0).any()):
        raise ValueError('ordinary random walks require finite nonnegative weights')


def normalized_modality(a: torch.Tensor) -> torch.Tensor:
    validate_adjacency(a)
    x = a.clone()
    x.fill_diagonal_(0)
    mass = x.sum(1, keepdim=True)
    return x / torch.where(mass > 0, mass, torch.ones_like(mass))


def transition(ppi: torch.Tensor, regulatory: torch.Tensor, beta: float = .5) -> tuple[torch.Tensor, dict]:
    """Row-stochastic mixture; omit missing modalities and renormalize the rest."""
    if ppi.shape != regulatory.shape or not 0 <= beta <= 1:
        raise ValueError('incompatible graph shapes or invalid mixture')
    p = normalized_modality(ppi)
    g = normalized_modality(regulatory)
    joint = (1 - beta) * p + beta * g
    mass = joint.sum(1, keepdim=True)
    empty = mass[:, 0] == 0
    m = joint / torch.where(mass > 0, mass, torch.ones_like(mass))
    rows = torch.where(empty)[0]
    m[rows, rows] = 1
    validate_adjacency(m)
    torch.testing.assert_close(m.sum(1), torch.ones(len(m), device=m.device), rtol=0, atol=3e-6)
    if bool(((joint > 0) & (m <= 0)).any()):
        raise AssertionError('a positive input connection disappeared')
    return m, {'nodes': len(m), 'biological_transition_entries': int((joint > 0).sum()),
               'biological_active_rows': int((~empty).sum()), 'numerical_dangling_self_loops': int(empty.sum()),
               'transition_nonzeros': int((m > 0).sum()), 'negative_entries': 0,
               'row_mass_max_abs_error': float((m.sum(1) - 1).abs().max()),
               'positive_edges_retained': True, 'beta': beta,
               'diagonal_policy': 'remove input self edges before modality normalization; add numerical loops only to fully dangling rows'}


def propagate(m: torch.Tensor, restart: torch.Tensor, alpha: float = .15, iterations: int = 30) -> tuple[torch.Tensor, dict]:
    validate_adjacency(m)
    if restart.shape != m.shape or not 0 < alpha <= 1 or iterations < 1:
        raise ValueError('invalid PPR parameters')
    validate_adjacency(restart)
    torch.testing.assert_close(m.sum(1), torch.ones(len(m), device=m.device), rtol=0, atol=3e-6)
    torch.testing.assert_close(restart.sum(1), torch.ones(len(m), device=m.device), rtol=0, atol=3e-6)
    p = restart.clone()
    for _ in range(iterations):
        p = alpha * restart + (1 - alpha) * (p @ m)
    residual = alpha * restart + (1 - alpha) * (p @ m) - p
    flow = p - alpha * restart
    return p, {'iterations': iterations, 'alpha': alpha, 'finite': bool(torch.isfinite(p).all()),
               'fixed_point_max_abs_residual': float(residual.abs().max()),
               'fixed_point_max_row_l1_residual': float(residual.abs().sum(1).max()),
               'row_mass_max_abs_error': float((p.sum(1) - 1).abs().max()),
               'rows_equal_alpha_restart': int(torch.all(flow == 0, dim=1).sum()),
               'flow_vs_alpha_restart_relative_frobenius': float(torch.linalg.vector_norm(flow) / torch.linalg.vector_norm(p)),
               'change_vs_full_restart_relative_frobenius': float(torch.linalg.vector_norm(p - restart) / torch.linalg.vector_norm(p)),
               'convergence_claim': 'finite iteration result; residual reported, not silently asserted converged'}


def ripple(m: torch.Tensor, depth: int = 4, gamma: float = .5) -> torch.Tensor:
    """Symmetric normalized damped walk; numerical dangling loops are excluded."""
    validate_adjacency(m)
    a = .5 * (m + m.T)
    a.fill_diagonal_(0)
    degree = a.sum(1)
    inv = torch.zeros_like(degree)
    active = degree > 0
    inv[active] = torch.rsqrt(degree[active])
    w = inv[:, None] * a * inv[None, :]
    current = torch.eye(len(m), device=m.device, dtype=m.dtype)
    result = torch.zeros_like(m)
    for step in range(1, depth + 1):
        current = current @ w
        result += gamma ** step * current
    if not bool(torch.isfinite(result).all()):
        raise ValueError('nonfinite ripple')
    return result


def rewire_directed(a: np.ndarray, seed: int = 71817, swaps_per_edge: int = 10) -> tuple[np.ndarray, dict]:
    """Directed double-edge swaps preserve every named in/out degree exactly."""
    x = np.asarray(a)
    if x.ndim != 2 or x.shape[0] != x.shape[1] or np.any(x < 0) or not np.isfinite(x).all():
        raise ValueError('invalid directed graph')
    binary = x > 0
    np.fill_diagonal(binary, False)
    edges = np.argwhere(binary).astype(np.int64)
    pairs = set(map(tuple, edges.tolist()))
    if np.any(x[binary] != 1):
        raise ValueError('this predeclared null requires binary thresholded Joung magnitudes')
    target = swaps_per_edge * len(edges)
    rng = np.random.default_rng(seed)
    accepted = attempts = 0
    while accepted < target and attempts < max(1000, target * 100):
        attempts += 1
        i, j = rng.integers(len(edges), size=2)
        u, v = map(int, edges[i]); s, t = map(int, edges[j])
        if i == j or u == s or v == t or u == t or s == v or (u, t) in pairs or (s, v) in pairs:
            continue
        pairs.remove((u, v)); pairs.remove((s, t))
        pairs.add((u, t)); pairs.add((s, v))
        edges[i] = (u, t); edges[j] = (s, v)
        accepted += 1
    if accepted != target:
        raise RuntimeError('directed null failed its prespecified swap budget')
    result = np.zeros_like(x)
    result[edges[:, 0], edges[:, 1]] = 1
    np.testing.assert_array_equal(result.sum(0), binary.sum(0))
    np.testing.assert_array_equal(result.sum(1), binary.sum(1))
    if np.any(np.diag(result)):
        raise AssertionError('null created self edges')
    return result, {'seed': seed, 'accepted_swaps': accepted, 'attempts': attempts,
                    'swaps_per_edge': swaps_per_edge, 'edges': len(edges),
                    'in_degree_exact': True, 'out_degree_exact': True,
                    'original_edges_remaining': int(np.sum((result > 0) & binary)),
                    'qualification': 'one finite directed rewiring chain, not a uniform-random-graph claim'}


def unit_checks(device: str = 'cpu') -> dict:
    a = torch.zeros((4, 4), device=device)
    a[0, 1] = .25; a[1, 2] = 2
    m, diag = transition(torch.zeros_like(a), a)
    torch.testing.assert_close(m, torch.tensor([[0,1,0,0],[0,0,1,0],[0,0,1,0],[0,0,0,1]], device=device, dtype=a.dtype))
    reverse, _ = transition(torch.zeros_like(a), a.T)
    forward, _ = propagate(m, torch.eye(4, device=device), iterations=30)
    backward, _ = propagate(reverse, torch.eye(4, device=device), iterations=30)
    assert forward[0, 2] > 0 and forward[2, 0] == 0
    assert backward[2, 0] > 0 and backward[0, 2] == 0
    torch.testing.assert_close(forward[3], torch.tensor([0.,0.,0.,1.], device=device))
    sparse = torch.eye(4, device=device)
    for _ in range(30):
        sparse = .15 * torch.eye(4, device=device) + .85 * torch.sparse.mm(m.T.to_sparse(), sparse.T).T
    torch.testing.assert_close(sparse, forward, rtol=0, atol=1e-6)
    exact = .15 * torch.linalg.inv(torch.eye(4, device=device) - .85 * m)
    torch.testing.assert_close(exact, forward, rtol=1e-5, atol=1e-5)
    bad = a.clone(); bad[3, 0] = -.1
    try:
        transition(bad, a)
    except ValueError:
        pass
    else:
        raise AssertionError('negative transition input was not rejected')
    rp = ripple(m)
    assert torch.all(rp[3] == 0) and bool((rp[:3] != 0).any())
    return {'negative_adjacency_rejected': True, 'subunit_weight_normalized': True,
            'directed_forward_reverse_correct': True, 'dangling_self_loop_correct': True,
            'sparse_dense_agreement': True, 'toy_matches_fixed_point': True,
            'isolated_ripple_zero': True, 'positive_edges_preserved': diag['positive_edges_retained']}
