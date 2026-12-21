"""Reconstruct the adopted GenePT prior from the publisher's embedding archive."""

from __future__ import annotations

import pickle
import zipfile
from typing import override

import numpy as np
import torch
from numpy._core.multiarray import _reconstruct, scalar

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.files import FileSource, open_binary
from rico.identifiers import load_gene_catalog

GENEPT_ARCHIVE_SHA256 = (
    "3f4b1971c1fc80875a699244cf467cd414b1b8883620726da55ef8c28603a20d"
)
GENEPT_MEMBER = "data_embedding/GPT_3_5_gene_embeddings.pickle"


class ArrayUnpickler(pickle.Unpickler):
    """Read NumPy arrays while rejecting executable classes in the source pickle."""

    @override
    def find_class(self, module: str, name: str) -> object:
        """Allow only the array constructors used by the published embeddings."""
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): _reconstruct,
            ("numpy.core.multiarray", "scalar"): scalar,
            ("numpy._core.multiarray", "scalar"): scalar,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(
                f"Unsupported serialized class: {module}.{name}"
            )
        return allowed[module, name]


def read_genept_embeddings(
    archive: FileSource, names: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Match case-insensitive gene symbols, excluding missing or invalid vectors."""
    with (
        open_binary(archive) as stream,
        zipfile.ZipFile(stream) as bundle,
        bundle.open(GENEPT_MEMBER) as vectors,
    ):
        raw = ArrayUnpickler(vectors).load()
    if not isinstance(raw, dict):
        raise ValueError("GenePT source must contain a gene-symbol dictionary")
    wanted = {name.upper() for name in names}
    found = {}
    for key, value in raw.items():
        symbol = str(key).upper()
        if symbol not in wanted:
            continue
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
        if vector.shape != (1536,):
            raise ValueError("GenePT vectors must have 1,536 coordinates")
        if not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
            continue
        if symbol in found and not np.array_equal(found[symbol], vector):
            raise ValueError(f"Ambiguous case-insensitive GenePT symbol: {symbol}")
        found[symbol] = vector
    return found


def fit_genept_identity(
    archive: FileSource,
    catalog_path: FileSource,
    partitions: PerturbationSplitOrder,
    *,
    device: str,
) -> dict[str, object]:
    """Fit 64 standardized PCA coordinates on covered original FIT genes only."""
    if file_sha256(archive) != GENEPT_ARCHIVE_SHA256:
        raise ValueError("GenePT archive differs from the original published source")
    names = partitions.fit + partitions.tune + partitions.hold
    catalog = load_gene_catalog(catalog_path)
    labels = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    identities = [labels[name.casefold()] for name in names]
    selected = range(len(partitions.fit))
    found = read_genept_embeddings(archive, names)
    present = np.asarray([name.upper() in found for name in names])
    vectors = np.zeros((len(names), 1536), dtype=np.float32)
    for row, name in enumerate(names):
        if present[row]:
            vectors[row] = found[name.upper()]
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    covered_fit = [row for row in selected if present[row]]
    if len(covered_fit) < 65:
        raise ValueError("GenePT identity requires at least 65 covered FIT genes")
    values = torch.as_tensor(vectors, device=device)
    fit = values[covered_fit]
    mean = fit.mean(0, keepdim=True)
    devices: list[int] = [values.device.index or 0] if values.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(123561)
        _, singular, basis = torch.pca_lowrank(fit - mean, q=64, center=False, niter=2)
    pivot = basis.abs().argmax(0)
    sign = basis[pivot, torch.arange(64, device=device)].sign()
    basis *= torch.where(sign == 0, 1.0, sign)
    fit_pc = (fit - mean) @ basis
    pc_mean = fit_pc.mean(0, keepdim=True)
    pc_scale = fit_pc.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    result = torch.zeros((len(names), 64), device=device)
    covered = np.flatnonzero(present).tolist()
    result[covered] = ((values[covered] - mean) @ basis - pc_mean) / pc_scale
    return {
        "features": result.cpu(),
        "present": torch.from_numpy(present),
        "hgnc_ids": identities,
        "fit_hgnc_ids": identities[: len(partitions.fit)],
        "covered_fit_hgnc_ids": [identities[row] for row in covered_fit],
        "input_mean": mean.cpu(),
        "basis": basis.cpu(),
        "pc_mean": pc_mean.cpu(),
        "pc_scale": pc_scale.cpu(),
        "singular_values": singular.cpu(),
        "source_sha256": GENEPT_ARCHIVE_SHA256,
        "catalog_sha256": file_sha256(catalog_path),
        "seed": 123561,
        "fit_only": True,
    }
