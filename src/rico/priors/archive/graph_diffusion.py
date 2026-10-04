"""Closed-form graph diffusion operators on multiplex PPI and Gene Regulatory Networks.

This module computes Personalized PageRank (PPR Source, PPR Sink) and localized Ripple
neighborhood operators in closed form without heuristic neural network completion.
Orphan nodes (genes with zero directed regulatory degree) are seamlessly handled
via coupled multiplex physical interaction diffusion (PPI) and prior-weighted
homologous restart teleportation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class GraphDiffusionResult:
    """Encapsulates the computed 256D graph diffusion embeddings and metadata."""

    ppr_src: np.ndarray  # Shape: (N, dim)
    ppr_snk: np.ndarray  # Shape: (N, dim)
    ripple: np.ndarray  # Shape: (N, dim)
    genes: tuple[str, ...]
    dim: int


def build_directed_grn_adjacency(
    edges: Sequence[tuple[str, str, int]],
    gene_list: Sequence[str],
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Construct directed adjacency matrix A where A[u, v] > 0 for u -> v."""
    idx = {gene: i for i, gene in enumerate(gene_list)}
    n = len(gene_list)
    valid_edges = [
        (idx[src], idx[tgt], weight)
        for src, tgt, weight in edges
        if src in idx and tgt in idx
    ]

    A = torch.zeros((n, n), dtype=torch.float32, device=device)
    if valid_edges:
        rows = torch.tensor(
            [e[0] for e in valid_edges], dtype=torch.long, device=device
        )
        cols = torch.tensor(
            [e[1] for e in valid_edges], dtype=torch.long, device=device
        )
        weights = torch.tensor(
            [float(e[2]) for e in valid_edges], dtype=torch.float32, device=device
        )
        A.index_put_((rows, cols), weights, accumulate=True)
    A.fill_diagonal_(0.0)
    return A


def build_multiplex_adjacency(
    ppi_adj: torch.Tensor,
    grn_adj: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """Fuse undirected physical PPI and directed regulatory GRN into a multiplex transition topology."""
    # Normalize each modality's degree distribution before convex combination
    d_ppi = ppi_adj.sum(dim=1, keepdim=True)
    norm_ppi = torch.where(d_ppi > 0, ppi_adj / torch.clamp(d_ppi, min=1.0), ppi_adj)

    d_grn = grn_adj.sum(dim=1, keepdim=True)
    norm_grn = torch.where(d_grn > 0, grn_adj / torch.clamp(d_grn, min=1.0), grn_adj)

    A_joint = (1.0 - beta) * norm_ppi + beta * norm_grn
    A_joint.fill_diagonal_(0.0)
    return A_joint


def compute_homology_restart_matrix(
    prior_matrix: np.ndarray,
    orphan_mask: torch.Tensor,
    top_k: int = 10,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Compute prior-weighted restart teleportation vectors for orphan genes."""
    n = prior_matrix.shape[0]
    X = torch.from_numpy(prior_matrix).to(device=device, dtype=torch.float32)
    # Cosine similarity kernel
    norms = torch.norm(X, dim=1, keepdim=True)
    norms = torch.where(norms > 1e-6, norms, torch.ones_like(norms))
    X_norm = X / norms
    sim = torch.mm(X_norm, X_norm.t())
    sim.fill_diagonal_(0.0)

    # Keep top-k neighbors
    topk_vals, topk_idx = torch.topk(sim, k=min(top_k, n - 1), dim=1)
    topk_vals = torch.clamp(topk_vals, min=0.0)

    restart_mat = torch.eye(n, dtype=torch.float32, device=device)
    # Update all orphan restart rows in one device operation. Avoid Python indexing
    # of CUDA scalars, which otherwise synchronizes the host once per gene.
    orphan_rows = torch.nonzero(orphan_mask, as_tuple=False).flatten()
    if orphan_rows.numel() > 0:
        orphan_values = topk_vals.index_select(0, orphan_rows)
        orphan_indices = topk_idx.index_select(0, orphan_rows)
        value_sums = orphan_values.sum(dim=1, keepdim=True)
        normalized = orphan_values / value_sums.clamp_min(1.0e-6)
        replacements = torch.zeros(
            (orphan_rows.numel(), n), dtype=torch.float32, device=device
        )
        replacements.scatter_(1, orphan_indices, normalized)
        valid = value_sums.squeeze(1) > 1.0e-6
        existing = restart_mat.index_select(0, orphan_rows)
        replacements = torch.where(valid[:, None], replacements, existing)
        restart_mat.index_copy_(0, orphan_rows, replacements)
    return restart_mat


def compute_closed_form_ppr(
    A: torch.Tensor,
    alpha: float = 0.15,
    n_iters: int = 30,
    restart_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute steady-state Personalized PageRank (PPR) across all nodes."""
    n = A.shape[0]
    # Row normalize to transition matrix M
    d_out = A.sum(dim=1, keepdim=True)
    M = torch.where(d_out > 0, A / torch.clamp(d_out, min=1.0), torch.zeros_like(A))

    if restart_matrix is None:
        E_init = torch.eye(n, dtype=torch.float32, device=A.device)
    else:
        E_init = restart_matrix.clone()

    P = E_init.clone()
    alpha_t = alpha
    one_minus_alpha = 1.0 - alpha

    for _ in range(n_iters):
        P = alpha_t * E_init + one_minus_alpha * torch.mm(P, M)
    return P


def compute_closed_form_ripple(
    A: torch.Tensor,
    L: int = 4,
    gamma: float = 0.5,
) -> torch.Tensor:
    """Compute symmetric damped multi-hop Ripple operator."""
    d_out = A.sum(dim=1)
    d_in = A.sum(dim=0)
    d_out_inv = torch.where(d_out > 0, torch.rsqrt(d_out), torch.zeros_like(d_out))
    d_in_inv = torch.where(d_in > 0, torch.rsqrt(d_in), torch.zeros_like(d_in))

    W = d_out_inv.unsqueeze(1) * A * d_in_inv.unsqueeze(0)

    n = A.shape[0]
    current = torch.eye(n, dtype=torch.float32, device=A.device)
    ripple = torch.zeros((n, n), dtype=torch.float32, device=A.device)

    for ell in range(1, L + 1):
        current = torch.mm(current, W)
        ripple += (gamma**ell) * current
    return ripple


def randomized_svd_projection(
    matrix_tensor: torch.Tensor | np.ndarray,
    dim: int = 256,
    seed: int = 42,
) -> np.ndarray:
    """Project a dense GPU/CPU matrix to low-rank singular coordinates using PyTorch."""
    if not isinstance(matrix_tensor, torch.Tensor):
        matrix_tensor = torch.from_numpy(matrix_tensor).float()
    else:
        matrix_tensor = matrix_tensor.float()

    q = min(dim, matrix_tensor.shape[0], matrix_tensor.shape[1])
    torch.manual_seed(seed)
    u, singular, _ = torch.svd_lowrank(matrix_tensor, q=q, niter=5)
    projected = u[:, :q] * singular[:q]
    # Canonicalize signs before crossing the device boundary.
    columns = torch.arange(q, device=projected.device)
    pivots = projected.abs().argmax(dim=0)
    signs = torch.sign(projected[pivots, columns])
    signs = torch.where(signs == 0.0, torch.ones_like(signs), signs)
    projected = projected * signs.unsqueeze(0)
    return projected.detach().cpu().numpy().astype(np.float32)


def compute_multiplex_diffusion_operators(
    gene_list: Sequence[str],
    grn_edges: Sequence[tuple[str, str, int]],
    ppi_adjacency: np.ndarray,
    homology_prior: np.ndarray | None = None,
    alpha: float = 0.15,
    n_iters: int = 30,
    ripple_l: int = 4,
    ripple_gamma: float = 0.5,
    multiplex_beta: float = 0.5,
    svd_dim: int = 256,
    device: str | torch.device = "cpu",
) -> GraphDiffusionResult:
    """Compute closed-form PPR Source, PPR Sink, and Ripple on coupled multiplex graph."""
    device = torch.device(device)

    # 1. Tensorize GRN and PPI
    grn_adj = build_directed_grn_adjacency(grn_edges, gene_list, device=device)
    ppi_adj = torch.from_numpy(ppi_adjacency).to(device=device, dtype=torch.float32)

    # Detect orphan nodes (nodes with 0 incoming or 0 outgoing GRN edges)
    orphan_src_mask = grn_adj.sum(dim=1) == 0
    orphan_snk_mask = grn_adj.sum(dim=0) == 0

    # 2. Build multiplex transition topologies
    A_multiplex_src = build_multiplex_adjacency(ppi_adj, grn_adj, beta=multiplex_beta)
    A_multiplex_snk = build_multiplex_adjacency(
        ppi_adj.t(), grn_adj.t(), beta=multiplex_beta
    )

    # 3. Compute restart distributions
    restart_src = None
    restart_snk = None
    if homology_prior is not None:
        restart_src = compute_homology_restart_matrix(
            homology_prior, orphan_src_mask, top_k=10, device=device
        )
        restart_snk = compute_homology_restart_matrix(
            homology_prior, orphan_snk_mask, top_k=10, device=device
        )

    # 4. Compute PPR Source (Forward flow)
    ppr_src_dense = compute_closed_form_ppr(
        A_multiplex_src, alpha=alpha, n_iters=n_iters, restart_matrix=restart_src
    )
    ppr_src_emb = randomized_svd_projection(ppr_src_dense, dim=svd_dim)

    # 5. Compute PPR Sink (Backward flow)
    ppr_snk_dense = compute_closed_form_ppr(
        A_multiplex_snk, alpha=alpha, n_iters=n_iters, restart_matrix=restart_snk
    )
    ppr_snk_emb = randomized_svd_projection(ppr_snk_dense, dim=svd_dim)

    # 6. Compute Ripple (Localized symmetric expansion)
    A_sym = 0.5 * (A_multiplex_src + A_multiplex_src.t())
    ripple_dense = compute_closed_form_ripple(A_sym, L=ripple_l, gamma=ripple_gamma)
    ripple_emb = randomized_svd_projection(ripple_dense, dim=svd_dim)

    return GraphDiffusionResult(
        ppr_src=ppr_src_emb,
        ppr_snk=ppr_snk_emb,
        ripple=ripple_emb,
        genes=tuple(gene_list),
        dim=svd_dim,
    )
