"""Fit the MIL interaction coordinates from the STRING association graph."""

from __future__ import annotations

import numpy as np
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.files import FileSource, open_binary
from rico.identifiers import load_gene_catalog


def fit_interaction_identity(
    union_path: FileSource,
    catalog_path: FileSource,
    partitions: PerturbationSplitOrder,
    *,
    device: str,
    width: int = 112,
) -> dict[str, object]:
    """Normalize gene profiles and estimate the mean, scale and PCA basis on FIT rows."""
    catalog = load_gene_catalog(catalog_path)
    labels = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    names = partitions.fit + partitions.tune + partitions.hold
    identifiers = [labels[name.casefold()] for name in names]
    with (
        open_binary(union_path) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        axis = archive["hgnc_ids"].astype(str).tolist()
        matrix = archive["E"].astype(np.float32)
    if len(axis) != len(set(axis)) or set(axis) != {
        gene.hgnc_id for gene in catalog.genes
    }:
        raise ValueError("MIL PPI union identities differ from the gene catalog")
    if matrix.ndim != 2 or len(matrix) != len(axis) or not np.isfinite(matrix).all():
        raise ValueError("MIL PPI union dimensions or values differ")
    lookup = {identity: index for index, identity in enumerate(axis)}
    rows = matrix[[lookup[identity] for identity in identifiers]]
    rows /= np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
    fit = rows[: len(partitions.fit)]
    mean = fit.mean(0, keepdims=True)
    scale = fit.std(0, keepdims=True)
    scale = np.where(scale > 1e-6, scale, 1.0).astype(np.float32)
    standardized = (rows - mean) / scale
    values = torch.as_tensor(standardized, dtype=torch.float32, device=device)
    if width <= 0 or min(len(fit) - 1, values.shape[1]) < width:
        raise ValueError(
            "MIL interaction identity width exceeds supported FIT coordinates"
        )
    devices: list[int] = [values.device.index or 0] if values.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(0)
        _, _, basis = torch.pca_lowrank(
            values[: len(fit)], q=width, center=False, niter=2
        )
    basis = basis.clone()
    pivot = basis.abs().argmax(0)
    sign = basis[pivot, torch.arange(width, device=values.device)].sign()
    basis *= torch.where(sign < 0, -1.0, 1.0)[None]
    return {
        "features": (values @ basis).cpu(),
        "basis": basis.cpu(),
        "mean": torch.from_numpy(mean),
        "scale": torch.from_numpy(scale),
        "hgnc_ids": identifiers,
        "fit_hgnc_ids": identifiers[: len(partitions.fit)],
        "union_sha256": file_sha256(union_path),
        "catalog_sha256": file_sha256(catalog_path),
        "seed": 0,
        "fit_only": True,
    }
