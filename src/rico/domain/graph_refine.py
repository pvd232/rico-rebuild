"""Sparse graph refinement of the frozen Family64 descriptor block."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from rico.identifiers import GeneCatalog, load_gene_catalog
from rico.priors.family64 import load_prior_build


BLOCK_WIDTH = 64
FEATURE_WIDTH = 192


class SparseRelationAttentionLayer(nn.Module):
    """Attend over fixed PPI/GRN candidate neighbors with learned relation bias."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("graph width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.edge_bias = nn.Linear(3, heads, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.norm1 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
        self.norm2 = nn.LayerNorm(width)

    def forward(
        self,
        state: torch.Tensor,
        neighbors: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        count = state.shape[0]
        q = self.query(state).view(count, self.heads, self.head_width)
        k = self.key(state).view(count, self.heads, self.head_width)
        v = self.value(state).view(count, self.heads, self.head_width)
        neighbor_k = k[neighbors]
        neighbor_v = v[neighbors]
        logits = (
            q[:, None, :, :] * neighbor_k
        ).sum(dim=-1) / math.sqrt(float(self.head_width))
        logits = logits + self.edge_bias(edge_features)
        weights = torch.softmax(logits, dim=1)
        message = (weights[..., None] * neighbor_v).sum(dim=1).reshape(
            count, self.width
        )
        state = self.norm1(state + self.output(message))
        return self.norm2(state + self.ffn(state))


class GraphFamilyRefiner(nn.Module):
    """Learn a 64D graph-conditioned family representation and coefficient head."""

    def __init__(
        self,
        *,
        coefficient_dim: int,
        layers: int,
        heads: int,
    ) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.LayerNorm(BLOCK_WIDTH),
            nn.Linear(BLOCK_WIDTH, BLOCK_WIDTH),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            SparseRelationAttentionLayer(BLOCK_WIDTH, heads)
            for _ in range(layers)
        )
        self.coefficient_head = nn.Linear(BLOCK_WIDTH, coefficient_dim)

    def forward(
        self,
        family64: torch.Tensor,
        neighbors: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.input(family64)
        for layer in self.layers:
            state = layer(state, neighbors, edge_features)
        return state, self.coefficient_head(state)


def family64_full_matrix(
    path: Path,
    catalog: GeneCatalog,
) -> tuple[
    torch.Tensor,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Reassemble frozen Family64 rows in canonical GeneCatalog order."""
    with np.load(path, allow_pickle=False) as archive:
        split_features = {
            "fit": np.asarray(archive["family64_fit"], dtype=np.float32),
            "tune": np.asarray(archive["family64_tune"], dtype=np.float32),
            "hold": np.asarray(archive["family64_hold_proxy"], dtype=np.float32),
        }
        split_labels = {
            "fit": np.asarray(archive["perts_fit"]).astype(str),
            "tune": np.asarray(archive["perts_tune"]).astype(str),
            "hold": np.asarray(archive["perts_hold_proxy"]).astype(str),
        }
        split_ids = {
            "fit": np.asarray(archive["hgnc_ids_fit"]).astype(str),
            "tune": np.asarray(archive["hgnc_ids_tune"]).astype(str),
            "hold": np.asarray(archive["hgnc_ids_hold_proxy"]).astype(str),
        }

    catalog_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    row_by_id = {value: index for index, value in enumerate(catalog_ids)}
    full = np.zeros((len(catalog_ids), BLOCK_WIDTH), dtype=np.float32)
    seen: set[str] = set()
    for split in ("fit", "tune", "hold"):
        if split_features[split].shape != (split_ids[split].size, BLOCK_WIDTH):
            raise ValueError(f"{split} Family64 dimensions are invalid")
        for row, hgnc_id in enumerate(split_ids[split]):
            if hgnc_id in seen or hgnc_id not in row_by_id:
                raise ValueError("Family64 identities do not form a catalog partition")
            seen.add(hgnc_id)
            full[row_by_id[hgnc_id]] = split_features[split][row]
    if seen != set(catalog_ids):
        raise ValueError("Family64 does not cover the complete GeneCatalog")
    return torch.from_numpy(full), split_features, split_labels, split_ids


def graph_candidates(
    *,
    gene_catalog: Path,
    ppi_spectral: Path,
    joung_tfatlas: Path,
    neighbor_count: int,
    device: torch.device,
) -> tuple[GeneCatalog, torch.Tensor, torch.Tensor]:
    """Build fixed sparse candidate neighbors directly on the selected device."""
    catalog = load_gene_catalog(gene_catalog)
    ppi = load_prior_build(ppi_spectral, catalog=catalog)
    joung = load_prior_build(joung_tfatlas, catalog=catalog)
    expected = tuple(gene.hgnc_id for gene in catalog.genes)
    if ppi.hgnc_ids != expected or joung.hgnc_ids != expected:
        raise ValueError("graph prior axes differ from GeneCatalog")

    ppi_tensor = torch.as_tensor(ppi.matrix, device=device, dtype=torch.float32)
    ppi_tensor = functional.normalize(ppi_tensor, dim=1)
    ppi_similarity = torch.clamp(ppi_tensor @ ppi_tensor.T, min=0.0)

    grn = torch.as_tensor(np.abs(joung.matrix), device=device, dtype=torch.float32)
    if grn.shape != ppi_similarity.shape:
        raise ValueError("Joung regulatory matrix must be square on the gene catalog")
    forward = grn / grn.amax(dim=1, keepdim=True).clamp_min(1.0e-8)
    reverse_raw = grn.T
    reverse = reverse_raw / reverse_raw.amax(dim=1, keepdim=True).clamp_min(1.0e-8)

    ppi_similarity.fill_diagonal_(0.0)
    forward.fill_diagonal_(0.0)
    reverse.fill_diagonal_(0.0)
    score = torch.maximum(ppi_similarity, torch.maximum(forward, reverse))
    k = min(neighbor_count, max(score.shape[1] - 1, 1))
    selected = torch.topk(score, k=k, dim=1)
    neighbors = selected.indices
    edge_features = torch.stack(
        (
            ppi_similarity.gather(1, neighbors),
            forward.gather(1, neighbors),
            reverse.gather(1, neighbors),
        ),
        dim=-1,
    )
    return catalog, neighbors, edge_features


def split_indices(
    catalog: GeneCatalog,
    split_ids: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Map split HGNC identities onto the canonical graph row axis."""
    row_by_id = {
        gene.hgnc_id: index for index, gene in enumerate(catalog.genes)
    }
    return {
        split: torch.as_tensor(
            [row_by_id[value] for value in split_ids[split]],
            device=device,
            dtype=torch.long,
        )
        for split in ("fit", "tune", "hold")
    }


def standardize_refined_family(
    states: dict[str, np.ndarray],
    *,
    scale: float,
) -> dict[str, np.ndarray]:
    """Use FIT+TUNE statistics exactly once to produce a scaled 64D family block."""
    train = np.concatenate((states["fit"], states["tune"]), axis=0)
    mean = train.mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(train.std(axis=0, keepdims=True), 1.0e-6).astype(np.float32)
    return {
        split: (float(scale) * (states[split] - mean) / std).astype(np.float32)
        for split in ("fit", "tune", "hold")
    }


def replace_family_block(
    frozen_descriptor_path: Path,
    refined_family: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Replace only columns 128:192; frozen cluster64 and SVD64 stay byte-identical."""
    with np.load(frozen_descriptor_path, allow_pickle=False) as archive:
        base = {
            "fit": np.asarray(archive["feature_fit"], dtype=np.float32),
            "tune": np.asarray(archive["feature_tune"], dtype=np.float32),
            "hold": np.asarray(archive["feature_hold_proxy"], dtype=np.float32),
        }
        labels = {
            "perts_fit": np.asarray(archive["perts_fit"]).astype(str),
            "perts_tune": np.asarray(archive["perts_tune"]).astype(str),
            "perts_hold": np.asarray(archive["perts_hold"]).astype(str),
        }
    arrays: dict[str, np.ndarray] = dict(labels)
    for split, output_key in (
        ("fit", "feature_fit"),
        ("tune", "feature_tune"),
        ("hold", "feature_hold_proxy"),
    ):
        if base[split].shape[1] != FEATURE_WIDTH:
            raise ValueError("frozen descriptor is not 192D")
        if refined_family[split].shape != (base[split].shape[0], BLOCK_WIDTH):
            raise ValueError(f"refined family rows differ for {split}")
        arrays[output_key] = np.concatenate(
            (base[split][:, : 2 * BLOCK_WIDTH], refined_family[split]),
            axis=1,
        ).astype(np.float32)
        if not np.array_equal(
            arrays[output_key][:, : 2 * BLOCK_WIDTH],
            base[split][:, : 2 * BLOCK_WIDTH],
        ):
            raise AssertionError("frozen cluster/SVD blocks changed")
    return arrays
