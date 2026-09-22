"""Refine hold response-SVD descriptor columns with a PPI-only gene graph.

Top-level functions:
    `refine_hold_svd_with_ppi` loads one cluster descriptor archive, one
    family64 archive, one gene catalog, and one PPI prior archive, then replaces
    only the hold response-SVD descriptor block with PPI-smoothed values.
    `write_refined_cluster64_descriptors` persists the refined descriptor NPZ
    and JSON metadata atomically.

Example:
    python -m rico.commands.run_cluster64_hopfield \
      --root . \
      --device mps \
      --variant cluster64_unrotated_direct_whiten_svd64_fit_only_mps_k1600
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rico.domain.control_programs import write_deterministic_npz
from rico.files import write_bytes_atomic
from rico.hashing import ordered_strings_sha256, sha256_file, typed_array_sha256
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import load_prior_build


@dataclass(frozen=True, slots=True)
class PpiSvdRefinementBuild:
    """Carry refined descriptor arrays and their JSON-serializable metadata."""

    arrays: dict[str, np.ndarray]
    metadata: dict[str, Any]


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    """Read one NPZ archive into closed owned arrays."""
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]).copy() for name in archive.files}


def _split_hgnc_ids(family: dict[str, np.ndarray]) -> dict[str, tuple[str, ...]]:
    """Extract the family64 HGNC split axes required by descriptor rows."""
    required = ("hgnc_ids_fit", "hgnc_ids_tune", "hgnc_ids_hold_proxy")
    missing = tuple(name for name in required if name not in family)
    if missing:
        raise ValueError(f"family64 archive is missing HGNC split axes: {missing}")
    return {
        "fit": tuple(str(value) for value in family["hgnc_ids_fit"].tolist()),
        "tune": tuple(str(value) for value in family["hgnc_ids_tune"].tolist()),
        "hold": tuple(str(value) for value in family["hgnc_ids_hold_proxy"].tolist()),
    }


def _ppi_neighbors(
    matrix: np.ndarray,
    *,
    neighbor_count: int,
    ppi_power: float,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute row-normalized top PPI cosine neighbors without materializing N x N."""
    if matrix.ndim != 2:
        raise ValueError("PPI prior matrix must be two-dimensional")
    n_rows = matrix.shape[0]
    if n_rows < 2:
        raise ValueError("PPI prior matrix must contain at least two genes")

    k_eff = min(neighbor_count, n_rows - 1)
    normalized = np.asarray(matrix, dtype=np.float32)
    norm = np.maximum(np.linalg.norm(normalized, axis=1, keepdims=True), 1.0e-12)
    normalized = normalized / norm

    indices = np.empty((n_rows, k_eff), dtype=np.int64)
    weights = np.empty((n_rows, k_eff), dtype=np.float32)
    all_rows = np.arange(n_rows)

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        sim = normalized[start:end] @ normalized.T
        sim = np.maximum(sim, 0.0)
        sim[np.arange(end - start), all_rows[start:end]] = -np.inf
        local_idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        local_sim = np.take_along_axis(sim, local_idx, axis=1)
        order = np.argsort(-local_sim, axis=1)
        local_idx = np.take_along_axis(local_idx, order, axis=1)
        local_sim = np.take_along_axis(local_sim, order, axis=1)

        local_weight = np.power(np.maximum(local_sim, 0.0), ppi_power)
        row_sum = local_weight.sum(axis=1, keepdims=True)
        empty = row_sum[:, 0] <= 0.0
        if np.any(empty):
            local_weight[empty] = 1.0 / float(k_eff)
            row_sum = local_weight.sum(axis=1, keepdims=True)
        local_weight = local_weight / row_sum

        indices[start:end] = local_idx
        weights[start:end] = local_weight.astype(np.float32)

    return indices, weights


def _scatter_split_block(
    target: np.ndarray,
    *,
    catalog_index: dict[str, int],
    hgnc_ids: tuple[str, ...],
    block: np.ndarray,
) -> None:
    """Place one split's response-SVD descriptor block on catalog rows."""
    if block.shape[0] != len(hgnc_ids):
        raise ValueError("descriptor rows do not match family64 HGNC split axis")
    missing = tuple(hgnc_id for hgnc_id in hgnc_ids if hgnc_id not in catalog_index)
    if missing:
        raise ValueError(f"descriptor HGNC IDs are absent from gene catalog: {missing}")
    rows = np.asarray([catalog_index[hgnc_id] for hgnc_id in hgnc_ids], dtype=np.int64)
    target[rows] = block


def refine_hold_svd_with_ppi(
    *,
    cluster64_descriptors_path: Path,
    family64_path: Path,
    gene_catalog_path: Path,
    ppi_spectral_path: Path,
    response_svd_start: int = 64,
    response_svd_end: int = 128,
    neighbor_count: int = 8,
    alpha: float = 0.28,
    ppi_power: float = 0.5,
    steps: int = 1,
    expected_dimensions: int = 192,
) -> PpiSvdRefinementBuild:
    """Replace hold response-SVD descriptor columns with PPI-smoothed values."""
    if response_svd_start >= response_svd_end:
        raise ValueError("response_svd_start must be less than response_svd_end")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")

    descriptors = _read_npz(cluster64_descriptors_path)
    family = _read_npz(family64_path)
    catalog = load_gene_catalog(gene_catalog_path)
    ppi = load_prior_build(ppi_spectral_path, catalog=catalog)

    required_descriptor_keys = (
        "feature_fit",
        "feature_tune",
        "feature_hold_proxy",
        "perts_fit",
        "perts_tune",
        "perts_hold",
    )
    missing_descriptor_keys = tuple(
        name for name in required_descriptor_keys if name not in descriptors
    )
    if missing_descriptor_keys:
        raise ValueError(
            f"cluster descriptor archive is missing keys: {missing_descriptor_keys}"
        )

    refined = {name: value.copy() for name, value in descriptors.items()}
    for split_key in ("feature_fit", "feature_tune", "feature_hold_proxy"):
        if refined[split_key].ndim != 2:
            raise ValueError(f"{split_key} must be a two-dimensional array")
        if refined[split_key].shape[1] != expected_dimensions:
            raise ValueError(
                f"{split_key} width {refined[split_key].shape[1]} "
                f"does not match expected width {expected_dimensions}"
            )
        if response_svd_end > refined[split_key].shape[1]:
            raise ValueError("response-SVD block exceeds descriptor width")

    if ppi.hgnc_ids != tuple(gene.hgnc_id for gene in catalog.genes):
        raise ValueError("PPI prior row axis does not match the gene catalog")

    split_ids = _split_hgnc_ids(family)
    block_slice = slice(response_svd_start, response_svd_end)
    block_width = response_svd_end - response_svd_start
    catalog_index = {gene.hgnc_id: index for index, gene in enumerate(catalog.genes)}
    n_genes = len(catalog.genes)

    state = np.zeros((n_genes, block_width), dtype=np.float32)
    initial = np.zeros_like(state)
    known = np.zeros(n_genes, dtype=bool)

    _scatter_split_block(
        initial,
        catalog_index=catalog_index,
        hgnc_ids=split_ids["fit"],
        block=refined["feature_fit"][:, block_slice],
    )
    _scatter_split_block(
        initial,
        catalog_index=catalog_index,
        hgnc_ids=split_ids["tune"],
        block=refined["feature_tune"][:, block_slice],
    )
    _scatter_split_block(
        initial,
        catalog_index=catalog_index,
        hgnc_ids=split_ids["hold"],
        block=refined["feature_hold_proxy"][:, block_slice],
    )
    known[[catalog_index[hgnc_id] for hgnc_id in split_ids["fit"]]] = True
    known[[catalog_index[hgnc_id] for hgnc_id in split_ids["tune"]]] = True

    state[:] = initial
    neighbor_idx, neighbor_weight = _ppi_neighbors(
        ppi.matrix,
        neighbor_count=neighbor_count,
        ppi_power=ppi_power,
    )

    for _ in range(steps):
        message = np.sum(neighbor_weight[:, :, None] * state[neighbor_idx], axis=1)
        candidate = (1.0 - alpha) * initial + alpha * message
        state = np.where(known[:, None], initial, candidate).astype(np.float32)

    hold_rows = np.asarray(
        [catalog_index[hgnc_id] for hgnc_id in split_ids["hold"]], dtype=np.int64
    )
    refined["feature_hold_proxy"][:, block_slice] = state[hold_rows]

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "method": "ppi_only_hold_response_svd_descriptor_refinement_v1",
        "changed_descriptor_key": "feature_hold_proxy",
        "changed_column_start": response_svd_start,
        "changed_column_end": response_svd_end,
        "known_splits": ("fit", "tune"),
        "refined_split": "hold",
        "neighbor_count": neighbor_count,
        "alpha": alpha,
        "ppi_power": ppi_power,
        "steps": steps,
        "expected_dimensions": expected_dimensions,
        "source_sha256": {
            "cluster64_descriptors": sha256_file(cluster64_descriptors_path),
            "family64": sha256_file(family64_path),
            "gene_catalog": sha256_file(gene_catalog_path),
            "ppi_spectral": sha256_file(ppi_spectral_path),
        },
        "axis_sha256": {
            "fit_hgnc_ids": ordered_strings_sha256(split_ids["fit"]),
            "tune_hgnc_ids": ordered_strings_sha256(split_ids["tune"]),
            "hold_hgnc_ids": ordered_strings_sha256(split_ids["hold"]),
            "ppi_hgnc_ids": ordered_strings_sha256(ppi.hgnc_ids),
        },
        "descriptor_sha256": {
            name: typed_array_sha256(np.asarray(value))
            for name, value in refined.items()
        },
    }
    return PpiSvdRefinementBuild(arrays=refined, metadata=metadata)


def write_refined_cluster64_descriptors(
    destination: Path,
    metadata_destination: Path,
    build: PpiSvdRefinementBuild,
) -> None:
    """Persist refined descriptors and metadata atomically."""
    write_deterministic_npz(destination, **build.arrays)
    payload = json.dumps(build.metadata, indent=2, sort_keys=True).encode("utf-8")
    write_bytes_atomic(metadata_destination, payload)
