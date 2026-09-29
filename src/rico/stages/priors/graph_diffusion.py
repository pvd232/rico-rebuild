"""Expose multiplex closed-form graph diffusion as a bounded VIPER stage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import Field
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.files import write_bytes_atomic, write_npz_compressed_atomic
from rico.hashing import array_bytes_sha256
from rico.identifiers import GeneCatalog, load_gene_catalog
from rico.priors.family64 import load_prior_build
from rico.priors.graph_diffusion import (
    build_multiplex_adjacency,
    compute_closed_form_ppr,
    compute_closed_form_ripple,
    compute_homology_restart_matrix,
    randomized_svd_projection,
)

GrnSource = Literal["joung", "curated", "union"]
GraphDevice = Literal["auto", "cpu", "cuda", "mps"]


class MultiplexGraphConfig(BuildConfig):
    """Configure the closed-form coupled multiplex graph diffusion operator."""

    alpha: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Restart teleportation probability for Personalized PageRank.",
    )
    n_iters: int = Field(
        default=30,
        gt=0,
        description="Number of power-iteration diffusion steps for steady state.",
    )
    ripple_l: int = Field(
        default=4,
        gt=0,
        description="Maximum hop neighborhood depth for localized ripple expansion.",
    )
    ripple_gamma: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Geometric damping factor for ripple hop weights.",
    )
    multiplex_beta: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Convex mixture weight balancing physical PPI vs directed GRN.",
    )
    svd_dim: int = Field(
        default=256,
        gt=0,
        description="Number of singular value coordinates retained per operator.",
    )
    grn_source: GrnSource = Field(
        default="joung",
        description=(
            "Directed GRN adjacency source: Joung TF atlas, curated provider edges, "
            "or the union of both."
        ),
    )
    device: GraphDevice = Field(
        default="auto",
        description="Torch device for graph diffusion linear algebra.",
    )


@build(config=MultiplexGraphConfig)
def build_multiplex_graph_diffusion(
    context: StageContext[MultiplexGraphConfig],
) -> None:
    """Compute closed-form PPR Source, Sink, and Ripple on coupled multiplex graph."""
    catalog = load_gene_catalog(context.inputs["gene_catalog"])
    gene_family_build = load_prior_build(context.inputs["gene_family"], catalog=catalog)
    ppi_spectral_build = load_prior_build(
        context.inputs["ppi_spectral"], catalog=catalog
    )
    joung_build = load_prior_build(context.inputs["joung_tfatlas"], catalog=catalog)

    device = _resolve_graph_device(context.config.device)

    # 1. Physical interaction adjacency from ppi_spectral
    ppi_spectral_tensor = torch.as_tensor(
        ppi_spectral_build.matrix, device=device, dtype=torch.float32
    )
    ppi_adj = ppi_spectral_tensor @ ppi_spectral_tensor.T

    # 2. Directed regulatory adjacency from the configured GRN source.
    raw_grn_adj = torch.from_numpy(
        _selected_grn_adjacency(
            catalog=catalog,
            joung_matrix=joung_build.matrix,
            curated_edges_path=context.inputs.get("curated_grn_edges"),
            grn_source=context.config.grn_source,
        )
    ).to(device=device, dtype=torch.float32)

    # Detect orphan nodes
    orphan_src = raw_grn_adj.sum(dim=1) == 0
    orphan_snk = raw_grn_adj.sum(dim=0) == 0

    # 3. Multiplex transition matrices
    A_multiplex_src = build_multiplex_adjacency(
        ppi_adj, raw_grn_adj, beta=context.config.multiplex_beta
    )
    A_multiplex_snk = build_multiplex_adjacency(
        ppi_adj.t(), raw_grn_adj.t(), beta=context.config.multiplex_beta
    )

    # 4. Homologous restart teleportation kernels
    gf_matrix = gene_family_build.matrix
    restart_src = compute_homology_restart_matrix(
        gf_matrix, orphan_src, top_k=10, device=device
    )
    restart_snk = compute_homology_restart_matrix(
        gf_matrix, orphan_snk, top_k=10, device=device
    )

    # 5. Closed-form Personalized PageRank
    ppr_src_dense = compute_closed_form_ppr(
        A_multiplex_src,
        alpha=context.config.alpha,
        n_iters=context.config.n_iters,
        restart_matrix=restart_src,
    )
    ppr_src_emb = randomized_svd_projection(ppr_src_dense, dim=context.config.svd_dim)

    ppr_snk_dense = compute_closed_form_ppr(
        A_multiplex_snk,
        alpha=context.config.alpha,
        n_iters=context.config.n_iters,
        restart_matrix=restart_snk,
    )
    ppr_snk_emb = randomized_svd_projection(ppr_snk_dense, dim=context.config.svd_dim)

    # 6. Localized Ripple expansion
    A_sym = 0.5 * (A_multiplex_src + A_multiplex_src.t())
    ripple_dense = compute_closed_form_ripple(
        A_sym,
        L=context.config.ripple_l,
        gamma=context.config.ripple_gamma,
    )
    ripple_emb = randomized_svd_projection(ripple_dense, dim=context.config.svd_dim)

    # Publish outputs
    hgnc_ids = np.asarray([g.hgnc_id for g in catalog.genes])

    for name, emb in (
        ("ppr_src", ppr_src_emb),
        ("ppr_snk", ppr_snk_emb),
        ("ripple", ripple_emb),
    ):
        mask = np.abs(emb).sum(axis=1) > 1e-8
        write_npz_compressed_atomic(
            context.outputs[name],
            {
                "E": emb,
                "mask": mask,
                "hgnc_ids": hgnc_ids,
            },
        )

    metadata = {
        "schema_version": 1,
        "operator": "multiplex_closed_form_diffusion",
        "alpha": context.config.alpha,
        "n_iters": context.config.n_iters,
        "ripple_l": context.config.ripple_l,
        "ripple_gamma": context.config.ripple_gamma,
        "multiplex_beta": context.config.multiplex_beta,
        "svd_dim": context.config.svd_dim,
        "grn_source": context.config.grn_source,
        "genes_count": len(catalog.genes),
        "ppr_src_sha256": array_bytes_sha256(ppr_src_emb),
        "ppr_snk_sha256": array_bytes_sha256(ppr_snk_emb),
        "ripple_sha256": array_bytes_sha256(ripple_emb),
    }
    write_bytes_atomic(
        context.outputs["metadata"],
        json.dumps(metadata, indent=2).encode("utf-8"),
    )


def _selected_grn_adjacency(
    *,
    catalog: GeneCatalog,
    joung_matrix: np.ndarray,
    curated_edges_path: Path | None,
    grn_source: GrnSource,
) -> np.ndarray:
    """Return the directed GRN adjacency in canonical catalog row order."""
    joung_adjacency = np.abs(joung_matrix).astype(np.float32)
    if grn_source == "joung":
        return joung_adjacency

    if curated_edges_path is None:
        raise ValueError("curated_grn_edges input is required for curated GRN modes")
    curated_adjacency = _curated_edges_adjacency(catalog, curated_edges_path)
    if grn_source == "curated":
        return curated_adjacency
    if grn_source == "union":
        return np.maximum(joung_adjacency, curated_adjacency)
    raise ValueError(f"unsupported grn_source: {grn_source}")


def _resolve_graph_device(device: GraphDevice) -> torch.device:
    """Return the requested graph-diffusion torch device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("cuda graph diffusion requested but CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("mps graph diffusion requested but MPS is unavailable")
    return torch.device(device)


def _curated_edges_adjacency(catalog: GeneCatalog, edges_path: Path) -> np.ndarray:
    """Convert curated edge JSON into a directed adjacency matrix."""
    payload = json.loads(edges_path.read_text(encoding="utf-8"))
    edges = payload.get("edges")
    if not isinstance(edges, list):
        raise ValueError("curated GRN edge artifact must contain an edges list")

    row_by_label: dict[str, int] = {}
    for index, gene in enumerate(catalog.genes):
        for label in (gene.symbol, *gene.aliases):
            row_by_label[label.casefold()] = index

    adjacency = np.zeros((len(catalog.genes), len(catalog.genes)), dtype=np.float32)
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("curated GRN edge entries must be objects")
        source_gene = str(edge.get("source_gene", "")).casefold()
        target_gene = str(edge.get("target_gene", "")).casefold()
        source_index = row_by_label.get(source_gene)
        target_index = row_by_label.get(target_gene)
        if source_index is None or target_index is None or source_index == target_index:
            continue
        adjacency[source_index, target_index] = 1.0
    return adjacency
