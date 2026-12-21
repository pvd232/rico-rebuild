"""Build MIL chromatin evidence from original ENCODE links and AlphaGenome responses."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.files import BinaryInput, open_binary
from rico.identifiers import load_gene_catalog
from rico.priors.regulatory_profiles import (
    load_aligned_cache,
    occupancy_evidence,
    standardize_profiles,
)
from tools.mil_regulatory_promoters import build_region_topology


def _coordinates(
    cache: Path | BinaryInput, catalog_path: Path | BinaryInput
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align original gene intervals to the canonical catalog without reading responses."""
    catalog = load_gene_catalog(catalog_path)
    identifiers = np.asarray([gene.hgnc_id for gene in catalog.genes])
    names = np.asarray([gene.symbol for gene in catalog.genes])
    labels: dict[str, set[str]] = defaultdict(set)
    for gene in catalog.genes:
        for label in (gene.symbol, *gene.aliases):
            labels[label.casefold()].add(gene.hgnc_id)
    with open_binary(cache) as stream, np.load(stream, allow_pickle=True) as source:
        lookup = {}
        for index, name in enumerate(source["genes"].astype(str)):
            identities = labels[name.casefold()]
            if len(identities) != 1:
                raise ValueError(
                    "Original AlphaGenome gene identity is ambiguous: " + name
                )
            identity = next(iter(identities))
            if identity in lookup:
                raise ValueError("Repeated original AlphaGenome gene identity")
            lookup[identity] = index
        rows = [lookup[identity] for identity in identifiers]
        if not source["coverage_mask"][rows].all():
            raise ValueError("Original gene coordinate cache is incomplete")
        intervals = source["intervals"][rows].astype(str)
    return identifiers, names, intervals


def _abc_links(
    source: Path | BinaryInput, hgnc: Path | BinaryInput, identifiers: np.ndarray
) -> pd.DataFrame:
    """Join published ABC targets through exact Ensembl IDs and reviewed HGNC symbols."""
    documents = json.loads(hgnc.read_bytes())["response"]["docs"]
    ensembl = {
        row["ensembl_gene_id"]: row["hgnc_id"]
        for row in documents
        if row.get("ensembl_gene_id")
    }
    exact = {row["symbol"]: row["hgnc_id"] for row in documents}
    aliases: dict[str, set[str]] = defaultdict(set)
    for row in documents:
        for symbol in row.get("alias_symbol", []) + row.get("prev_symbol", []):
            aliases[symbol].add(row["hgnc_id"])
    with open_binary(source) as stream:
        frame = pd.read_csv(
            stream, compression="gzip", sep="\t", low_memory=False
        ).rename(columns={"#chr": "chr"})
    targets = []
    for name, identity in zip(
        frame.TargetGene, frame.TargetGeneEnsembl_ID, strict=True
    ):
        canonical = ensembl.get(str(identity).split(".")[0], exact.get(str(name)))
        if canonical is None and len(aliases[str(name)]) == 1:
            canonical = next(iter(aliases[str(name)]))
        targets.append(canonical)
    frame["hgnc_id"] = targets
    frame = cast(pd.DataFrame, frame.loc[frame.hgnc_id.isin(identifiers)]).copy()
    frame["gene_index"] = frame.hgnc_id.map(
        {identity: i for i, identity in enumerate(identifiers)}
    )
    return frame


def _ccre_support(source: Path | BinaryInput, regions: pd.DataFrame) -> np.ndarray:
    """Annotate interval overlap with cCREs independently of gene-link assignment."""
    with open_binary(source) as stream:
        records = pd.read_csv(
            stream,
            compression="gzip",
            sep="\t",
            header=None,
            dtype={0: str},
            low_memory=False,
        )
    chromosomes = {
        str(chromosome): block.iloc[:, 1:3].astype(np.int64).to_numpy()
        for chromosome, block in records.groupby(0)
    }
    supported = np.zeros(len(regions), bool)
    for row in regions.to_dict("records"):
        spans = chromosomes.get(row["chr"])
        if spans is not None:
            supported[row["region"]] = (
                (spans[:, 0] < row["end"]) & (spans[:, 1] > row["start"])
            ).any()
    return supported


def _standardized_links(edges: pd.DataFrame, fit_genes: np.ndarray) -> np.ndarray:
    """Fit cis-link feature normalization on links to FIT genes only."""
    values = np.stack(
        (
            np.log1p(edges.distance),
            np.log1p(edges.contact),
            edges.abc_score,
            edges.promoter,
            edges.contact_present,
            edges.published_abc,
        ),
        axis=1,
    ).astype(np.float32)
    fit = values[edges.gene.isin(fit_genes)]
    return (values - fit.mean(0)) / np.maximum(fit.std(0), 1e-6)


def build_regulatory_evidence(
    sources: Mapping[str, Path | BinaryInput], destination: Path, metadata: Path
) -> None:
    """Persist complete region evidence with FIT-fitted feature and occupancy statistics."""
    identifiers, names, intervals = _coordinates(
        sources["gene_cache"], sources["catalog"]
    )
    catalog = load_gene_catalog(sources["catalog"])
    labels = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    partitions = PerturbationSplitOrder.model_validate_json(
        sources["partitions"].read_bytes()
    )
    fit_ids = {labels[name.casefold()] for name in partitions.fit}
    fit_genes = np.flatnonzero(np.isin(identifiers, list(fit_ids)))
    abc = _abc_links(sources["abc"], sources["hgnc"], identifiers)
    coordinates, edges, _ = build_region_topology(abc, intervals, identifiers, names)
    regions = pd.DataFrame(coordinates, columns=pd.Index(["chr", "start", "end"]))
    regions.insert(0, "region", np.arange(len(regions)))
    regions["profile_start"] = (regions.start + regions.end) // 2 - 1024
    regions["profile_end"] = regions.profile_start + 2048
    fit_regions = np.unique(edges.loc[edges.gene.isin(fit_genes), "region"]).astype(
        np.int64
    )
    raw_context, raw_element, _ = load_aligned_cache(
        {
            "region_profiles.npz": sources["region_profiles"],
            "K562_metadata.json": sources["region_metadata"],
            "K562_binding_mapping.json": sources["binding_mapping"],
        },
        regions,
    )
    context, context_mean, context_std = standardize_profiles(raw_context, fit_regions)
    element, element_mean, element_std = standardize_profiles(raw_element, fit_regions)
    mapping = json.loads(sources["binding_mapping"].read_bytes())
    occupancy, element_binding, context_binding, thresholds, _ = occupancy_evidence(
        raw_element, element, context, fit_regions, mapping, identifiers
    )
    measured = (
        edges.groupby("region")[["dhs", "h3k27ac", "measured_present"]]
        .max()
        .reindex(range(len(regions)))
        .fillna(0)
        .to_numpy(np.float32)
    )
    observed = fit_regions[measured[fit_regions, 2] > 0]
    logged = np.log1p(measured[:, :2])
    measured_z = (logged - logged[observed].mean(0)) / np.maximum(
        logged[observed].std(0), 1e-6
    )
    measured_z[measured[:, 2] == 0] = 0
    length = np.log1p((regions.end - regions.start).to_numpy(np.float32))
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        hgnc_ids=identifiers,
        names=names,
        profiles=context,
        element_profiles=element,
        measured=np.concatenate(
            (
                measured_z,
                measured[:, 2:],
                _ccre_support(sources["ccre"], regions)[:, None],
            ),
            axis=1,
        ).astype(np.float32),
        availability=np.ones(len(regions), bool),
        occupancy_profiles=element_binding,
        context_occupancy_profiles=context_binding,
        occupancy_gene=occupancy.gene.to_numpy(np.int64),
        occupancy_region=occupancy.region.to_numpy(np.int64),
        edge_regions=edges.region.to_numpy(np.int64),
        edge_genes=edges.gene.to_numpy(np.int64),
        edge_features=_standardized_links(edges, fit_genes),
        region_log_length=(
            (length - length[fit_regions].mean())
            / max(float(length[fit_regions].std()), 1e-6)
        ).astype(np.float32),
        region_fit=fit_regions,
        normalization_mean=context_mean,
        normalization_std=context_std,
        element_normalization_mean=element_mean,
        element_normalization_std=element_std,
    )
    metadata.write_text(
        json.dumps(
            {
                "source_sha256": {
                    name: file_sha256(path) for name, path in sources.items()
                },
                "fit_hgnc_ids": sorted(fit_ids),
                "regions": len(regions),
                "cis_edges": len(edges),
                "occupancy_edges": len(occupancy),
                "occupancy_thresholds": thresholds,
                "fit_only": True,
                "response_labels_used": False,
            },
            indent=2,
        )
        + "\n"
    )
