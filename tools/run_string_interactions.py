"""Compare STRING and provider-union interaction features at 112 and 128 coordinates."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256, save_tensor_file
from rico.identifiers import load_gene_catalog
from rico.priors.mil_identity import fit_interaction_identity
from rico.stages.mil.config import MILTrainConfig
from tools.run_txpert_split import mil_inputs, train_mil, write_json


def map_proteins(aliases: Path, catalog_path: Path) -> tuple[dict[str, int], int]:
    """Join exact HGNC, Ensembl gene and approved-symbol aliases; reject conflicts."""
    catalog = load_gene_catalog(catalog_path)
    identifiers = {gene.hgnc_id: row for row, gene in enumerate(catalog.genes)}
    ensembl = {
        gene.ensembl_gene_id: row
        for row, gene in enumerate(catalog.genes)
        if gene.ensembl_gene_id
    }
    symbols = {gene.symbol: row for row, gene in enumerate(catalog.genes)}
    candidates: dict[str, set[int]] = defaultdict(set)
    with gzip.open(aliases, "rt") as source:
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
    downloads: Path,
    catalog_path: Path,
    partitions: PerturbationSplitOrder,
    output: Path,
) -> Path:
    """Collapse mapped protein edges by maximum confidence into a weighted gene graph."""
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "string.npz"
    if destination.exists() and (output / "string.json").exists():
        return destination
    aliases = downloads / "9606.protein.aliases.v12.0.txt.gz"
    links = downloads / "9606.protein.links.v12.0.txt.gz"
    catalog = load_gene_catalog(catalog_path)
    mapping, ambiguous = map_proteins(aliases, catalog_path)
    matrix = np.zeros((len(catalog.genes), len(catalog.genes)), np.float32)
    retained_records = 0
    with gzip.open(links, "rt") as source:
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
    write_json(
        output / "string.json",
        {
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
            "source_sha256": {
                str(path): file_sha256(path) for path in (aliases, links)
            },
        },
    )
    return destination


def main() -> None:
    """Train three MIL comparisons while keeping repaired control conditioning fixed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = json.loads((args.baseline / "sources.json").read_text())
    shared = {
        name: Path(path)
        for name, path in json.loads(
            (args.baseline / "shared_inputs.json").read_text()
        ).items()
    }
    partitions = PerturbationSplitOrder.model_validate_json(
        shared["partitions"].read_bytes()
    )
    graph = string_matrix(
        args.downloads, shared["catalog"], partitions, args.output / "graph"
    )
    results_path = args.output / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    write_json(args.output / "sources.json", source)
    write_json(
        args.output / "settings.json",
        {
            "baseline": str(args.baseline),
            "changed": "MIL interaction source and/or PCA width",
            "fixed": "all-treated OT, main Family64, control predictor, biological graph sources, training settings and evaluation truth",
            "seed": 123464,
            "viper_execution": False,
            "independent_replay": False,
            "trials": ["string112", "union128", "string128"],
        },
    )
    for name, prior, width in (
        ("string112", graph, 112),
        ("union128", Path(source["ppi_union"]), 128),
        ("string128", graph, 128),
    ):
        if any(row["trial"] == name for row in results):
            continue
        directory = args.output / "artifacts" / name
        directory.mkdir(parents=True, exist_ok=True)
        for reused in ("genept.pt", "process.npz", "regulatory.npz"):
            destination = directory / reused
            if not destination.exists():
                os.link(args.baseline / "artifacts/mil" / reused, destination)
        identity = directory / "ppi112.pt"
        if not identity.exists():
            save_tensor_file(
                identity,
                fit_interaction_identity(
                    prior, shared["catalog"], partitions, device="cuda", width=width
                ),
            )
        files = mil_inputs(source, shared, directory)
        files.update(
            test=Path(source["benchmark_split"]),
            scoring_truth=Path(source["benchmark_truth"]),
        )
        started = time.monotonic()
        result = train_mil(
            files, directory, MILTrainConfig.model_validate(source["mil_config"])
        )
        result.update(
            trial=name,
            interaction_width=width,
            training_seconds=time.monotonic() - started,
        )
        results.append(result)
        write_json(results_path, results)
        print("RESULT", json.dumps(result), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
