"""Map human STRING functional associations onto the canonical gene catalogue."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.files import FileSource, open_binary
from rico.identifiers import GeneCatalog, load_gene_catalog


def map_proteins(
    aliases: FileSource, catalog: GeneCatalog
) -> tuple[dict[str, int], int]:
    """Map a protein only when its HGNC, Ensembl and approved symbol matches agree."""
    identifiers = {gene.hgnc_id: row for row, gene in enumerate(catalog.genes)}
    ensembl = {
        gene.ensembl_gene_id: row
        for row, gene in enumerate(catalog.genes)
        if gene.ensembl_gene_id
    }
    symbols = {gene.symbol: row for row, gene in enumerate(catalog.genes)}
    candidates: dict[str, set[int]] = defaultdict(set)
    with (
        open_binary(aliases) as stream,
        gzip.open(stream, "rt", encoding="utf-8") as source,
    ):
        next(source)
        for line in source:
            protein, alias, provider = line.rstrip("\n").split("\t", 2)
            row = identifiers.get(alias, ensembl.get(alias))
            if row is None and "HGNC_symbol" in provider:
                row = symbols.get(alias)
            if row is not None:
                candidates[protein].add(row)
    return (
        {
            protein: next(iter(rows))
            for protein, rows in candidates.items()
            if len(rows) == 1
        },
        sum(len(rows) > 1 for rows in candidates.values()),
    )


def string_matrix(
    aliases: FileSource,
    links: FileSource,
    catalog_path: FileSource,
    partitions: PerturbationSplitOrder,
    destination: Path,
    metadata_path: Path,
) -> Path:
    """Collapse mapped protein edges by maximum confidence into a weighted gene graph."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    catalog = load_gene_catalog(catalog_path)
    mapping, ambiguous = map_proteins(aliases, catalog)
    matrix = np.zeros((len(catalog.genes), len(catalog.genes)), np.float32)
    retained_records = 0
    with (
        open_binary(links) as stream,
        gzip.open(stream, "rt", encoding="utf-8") as source,
    ):
        header = next(source).split()
        score_column = header.index("combined_score")
        for line in source:
            fields = line.split()
            score = int(fields[score_column])
            if score < 700:
                continue
            a, b = mapping.get(fields[0]), mapping.get(fields[1])
            if a is None or b is None or a == b:
                continue
            weight = score / 1000.0
            matrix[a, b] = matrix[b, a] = max(matrix[a, b], weight)
            retained_records += 1
    np.savez(destination, E=matrix, hgnc_ids=[gene.hgnc_id for gene in catalog.genes])
    mapped_rows = set(mapping.values())
    coverage: dict[str, Any] = {}
    lookup = {
        label: row
        for row, gene in enumerate(catalog.genes)
        for label in (gene.symbol, *gene.aliases)
    }
    for split in ("fit", "tune", "hold"):
        rows = [lookup[name] for name in getattr(partitions, split)]
        coverage[split] = {
            "genes": len(rows),
            "mapped": sum(row in mapped_rows for row in rows),
            "with_retained_edge": int(np.any(matrix[rows] > 0, axis=1).sum()),
            "unmapped": [
                name
                for name in getattr(partitions, split)
                if lookup[name] not in mapped_rows
            ],
            "without_retained_edge": [
                name
                for name in getattr(partitions, split)
                if not matrix[lookup[name]].any()
            ],
        }
    metadata = {
        "version": "12.0",
        "network": "human functional combined-score",
        "minimum_score": 700,
        "weight": "combined_score / 1000",
        "duplicate_gene_edges": "maximum confidence; undirected; no self edges",
        "ambiguous_proteins_excluded": ambiguous,
        "mapped_proteins": len(mapping),
        "retained_protein_records": retained_records,
        "gene_edges": int(np.count_nonzero(np.triu(matrix, 1))),
        "coverage": coverage,
        "source_sha256": {"aliases": file_sha256(aliases), "links": file_sha256(links)},
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return destination
