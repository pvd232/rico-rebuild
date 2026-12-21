"""Build an external DepMap coessentiality relation for the fixed HGNC catalog.

Pinned source: DepMap 24Q4 Public, article 27993248 version 1, file 51064667.
Construction uses external cell-line values and exact catalog identifiers.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import numpy as np

from rico.domain.mil.serialization import file_sha256
from rico.files import FileSource, open_binary
from rico.hashing import sha256_stream
from rico.identifiers import load_gene_catalog


def pairwise_complete_pearson(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use each pair's shared observations; constant pairs have zero correlation."""
    observed = np.isfinite(raw)
    values = np.where(observed, raw, 0.0)
    mask = observed.astype(np.float64)
    pair_counts = mask.T @ mask
    sums = values.T @ mask
    square_sums = (values * values).T @ mask
    covariance = values.T @ values - sums * sums.T / pair_counts
    pair_variance = square_sums - sums * sums / pair_counts
    denominator = np.sqrt(np.maximum(pair_variance * pair_variance.T, 0.0))
    corr = np.divide(
        covariance,
        denominator,
        out=np.zeros_like(covariance),
        where=denominator > 1e-12,
    )
    corr = np.clip(corr, -1, 1)
    return corr, pair_counts


def build_depmap_relation(
    source_path: FileSource,
    catalog_path: FileSource,
    destination: Path,
    metadata_destination: Path,
    *,
    top_k: int = 20,
) -> None:
    """Rebuild positive coessentiality edges using pairwise-complete Pearson values."""
    genes = load_gene_catalog(catalog_path).genes
    ids = np.asarray([g.hgnc_id for g in genes])
    if len(ids) != 2057:
        raise ValueError("DepMap expects the 2,057-gene K562 catalog")
    with open_binary(source_path) as stream:
        source_hash = sha256_stream(stream)
        size = stream.tell()
        if (
            size != 428678699
            or source_hash
            != "3d8f3ec6dbf2db7ff834b79b508622ec0b226f3518003fe96ecf5a4fcf167e3b"
        ):
            raise ValueError("Source differs from the pinned DepMap 24Q4 file")
        stream.seek(0)
        reader = csv.reader(io.TextIOWrapper(stream, encoding="utf-8", newline=""))
        header = next(reader)
        entrez_to_col = {}
        for i, label in enumerate(header[1:], 1):
            match = re.fullmatch(r"(.+) \((\d+)\)", label)
            if not match:
                raise ValueError("Unrecognized DepMap header: " + label)
            entrez = match.group(2)
            if entrez in entrez_to_col:
                raise ValueError("Ambiguous DepMap Entrez identifier: " + entrez)
            entrez_to_col[entrez] = i
        selected = [
            (i, entrez_to_col[g.entrez_gene_id])
            for i, g in enumerate(genes)
            if g.entrez_gene_id is not None and g.entrez_gene_id in entrez_to_col
        ]
        raw_rows: list[list[float]] = []
        models: list[str] = []
        for row in reader:
            models.append(row[0])
            raw_rows.append([float(row[j]) if row[j] else np.nan for _, j in selected])
    raw = np.asarray(raw_rows, np.float64)
    observed = np.isfinite(raw)
    counts = observed.sum(0)
    # Require broad source coverage before constructing a coessentiality prior.
    valid = counts >= 0.90 * len(models)
    mapped = np.asarray([i for i, _ in selected], np.int64)[valid]
    corr, pair_counts = pairwise_complete_pearson(raw[:, valid])
    assert np.isfinite(corr).all()
    assert np.allclose(corr, corr.T, atol=1e-12)
    # Verify a deterministic subset against direct pairwise-complete Pearson.
    for i, j in zip(
        np.arange(min(10, len(mapped))),
        np.arange(len(mapped) - 1, max(-1, len(mapped) - 11), -1),
    ):
        both = observed[:, valid][:, i] & observed[:, valid][:, j]
        a, b = raw[:, valid][both, i], raw[:, valid][both, j]
        expected = np.corrcoef(a, b)[0, 1]
        if np.isfinite(expected):
            assert abs(corr[i, j] - expected) < 1e-10
    np.fill_diagonal(corr, -np.inf)
    # Stable sorting provides deterministic catalog-order tie-breaking.
    neighbors = np.argsort(-corr, axis=1, kind="stable")[:, :top_k]
    scores = np.take_along_axis(corr, neighbors, axis=1)
    source = np.broadcast_to(np.arange(len(mapped))[:, None], neighbors.shape)
    keep = scores > 0
    pairs = np.column_stack((mapped[source[keep]], mapped[neighbors[keep]]))
    pairs = np.unique(np.concatenate((pairs, pairs[:, ::-1]), axis=0), axis=0)
    edges = pairs.T.astype(np.int64)
    assert not np.any(edges[0] == edges[1])
    assert set(map(tuple, pairs)) == set(map(tuple, pairs[:, ::-1]))
    covered = np.zeros(len(ids), bool)
    covered[mapped] = True
    degree = np.bincount(edges[0], minlength=len(ids))
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata_destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination, hgnc_ids=ids, relation_depmap=edges, observed_mask=covered
    )
    metadata = {
        "relation": "depmap",
        "semantics": "external Chronos gene-effect Pearson coessentiality across public cell lines",
        "source_release": "DepMap 24Q4 Public",
        "source_article_id": 27993248,
        "source_version": 1,
        "source_file_id": 51064667,
        "doi": "10.25452/figshare.plus.27993248.v1",
        "source_url": "https://ndownloader.figshare.com/files/51064667",
        "source_sha256": source_hash,
        "source_bytes": size,
        "source_expected_md5": "6edf7ade09b9b34199210b559d4745d3",
        "catalog_sha256": file_sha256(catalog_path),
        "script_sha256": file_sha256(Path(__file__)),
        "gene_mapping": "Exact Entrez ID from source column labels to fixed catalog, emit canonical HGNC IDs; no fuzzy aliases",
        "gene_count": len(ids),
        "source_gene_count": len(header) - 1,
        "cell_line_count": len(models),
        "mapped_gene_count": len(selected),
        "covered_gene_count": int(covered.sum()),
        "source_nonfinite_entries_mapped_genes": int((~observed).sum()),
        "source_observed_counts_min_median_max": [
            int(counts.min()),
            float(np.median(counts)),
            int(counts.max()),
        ],
        "included_pair_cell_line_count_min": int(pair_counts.min()),
        "missing_hgnc_ids": ids[~covered].tolist(),
        "cell_line_ids": models,
        "edge_policy": {
            "top_k": top_k,
            "similarity": "Pearson correlation across all source cell lines",
            "positive_only": True,
            "symmetrized_union": True,
            "self_edges": False,
            "tie_breaking": "stable catalog order",
            "training_edge_weight": "binary",
            "missing_values": "pairwise-complete Pearson; no imputation; gene requires >=90% observed cell lines",
            "constant_profiles": "zero correlation, hence no coessentiality edges",
        },
        "directed_edge_count": edges.shape[1],
        "undirected_edge_count": edges.shape[1] // 2,
        "degree_min_median_max": [
            int(degree.min()),
            float(np.median(degree)),
            int(degree.max()),
        ],
        "isolated_gene_count": int((degree == 0).sum()),
        "benchmark_response_arrays_opened": False,
        "tune_hold_response_usage": False,
        "split_membership_usage": False,
        "output_sha256": file_sha256(destination),
        "output_bytes": destination.stat().st_size,
    }
    metadata_destination.write_text(json.dumps(metadata, indent=2) + "\n")
