"""Select ABC promoters and prune redundant fallback assets without refitting.

Coordinates are GRCh38, zero-based, half-open. An ABC self-promoter replaces
the synthetic promoter only for its own gene and only if it contains the cached
TSS. Overlap alone is insufficient; every published ABC link is retained.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def self_promoter_mask(abc: pd.DataFrame) -> pd.Series:
    labels = abc["isSelfPromoter"].astype(str).str.strip().str.lower()
    if not labels.isin(("true", "false", "1", "0")).all():
        raise ValueError("Unrecognized ABC isSelfPromoter label")
    return labels.isin(("true", "1"))


def select_fallback_promoters(
    abc: pd.DataFrame, intervals: np.ndarray, hgnc_ids: np.ndarray, names: np.ndarray
) -> pd.DataFrame:
    """Return one auditable fallback decision per gene, using no response data."""
    self_promoters = defaultdict(list)
    for row in abc.loc[self_promoter_mask(abc)].to_dict("records"):
        self_promoters[int(row["gene_index"])].append(
            (str(row["chr"]), int(row["start"]), int(row["end"]))
        )

    decisions = []
    for gene, (interval, hgnc_id, name) in enumerate(
        zip(intervals, hgnc_ids, names, strict=True)
    ):
        chromosome, cache_start, cache_end = interval[:3]
        if int(cache_end) - int(cache_start) != 16384:
            raise ValueError("Cached TSS contract requires a 16,384 bp interval")
        tss = int(cache_start) + 8192
        annotated = sorted(set(self_promoters[gene]))
        covering = [
            region
            for region in annotated
            if region[0] == chromosome and region[1] <= tss < region[2]
        ]
        decisions.append(
            dict(
                gene=gene,
                hgnc_id=str(hgnc_id),
                name=str(name),
                chr=str(chromosome),
                cached_tss=tss,
                fallback_start=tss - 1024,
                fallback_end=tss + 1024,
                use_fallback=not covering,
                abc_self_promoters=len(annotated),
                covering_abc_self_promoters=len(covering),
                covering_regions=json.dumps(covering, separators=(",", ":")),
                reason="ABC_self_promoter_covers_cached_TSS"
                if covering
                else "no_covering_ABC_self_promoter",
            )
        )
    return pd.DataFrame(decisions)


def build_region_topology(
    abc: pd.DataFrame, intervals: np.ndarray, hgnc_ids: np.ndarray, names: np.ndarray
) -> tuple[list[tuple[str, int, int]], pd.DataFrame, pd.DataFrame]:
    """Build unique coordinate nodes and gene links after fallback selection."""
    audit = select_fallback_promoters(abc, intervals, hgnc_ids, names)
    regions: list[tuple[str, int, int]] = []
    lookup: dict[tuple[str, int, int], int] = {}
    links: list[dict[str, float | int]] = []

    def region_id(chromosome: str, start: int, end: int) -> int:
        coordinate = (str(chromosome), int(start), int(end))
        if coordinate not in lookup:
            lookup[coordinate] = len(regions)
            regions.append(coordinate)
        return lookup[coordinate]

    for row in audit.loc[audit.use_fallback].to_dict("records"):
        links.append(
            dict(
                region=region_id(
                    row["chr"], row["fallback_start"], row["fallback_end"]
                ),
                gene=row["gene"],
                promoter=1.0,
                abc_score=0.0,
                distance=0.0,
                contact=0.0,
                contact_present=0.0,
                dhs=0.0,
                h3k27ac=0.0,
                measured_present=0.0,
                published_abc=0.0,
            )
        )

    published = abc.assign(_self_promoter=self_promoter_mask(abc))
    for row in published.to_dict("records"):
        links.append(
            dict(
                region=region_id(row["chr"], row["start"], row["end"]),
                gene=int(row["gene_index"]),
                promoter=float(row["_self_promoter"]),
                abc_score=float(row["ABC.Score"]),
                distance=float(row["distance"]),
                contact=float(row["hic_contact"]),
                contact_present=1.0,
                dhs=float(row["normalized_dhs_enh"]),
                h3k27ac=float(row["normalized_h3k27ac_enh"]),
                measured_present=1.0,
                published_abc=1.0,
            )
        )
    edges = pd.DataFrame(links).groupby(["region", "gene"], as_index=False).max()
    return regions, edges, audit


def pending_requests(pending: pd.DataFrame) -> list[dict[str, Any]]:
    requests = []
    for chromosome, block in pending.groupby("chr"):
        centers = np.sort(((block.profile_start + block.profile_end) // 2).unique())
        covered_until = -1
        for center in centers:
            if center + 1024 <= covered_until:
                continue
            start = max(0, int(center) - 131072)
            end = start + 1048576
            requests.append(
                dict(
                    chromosome=chromosome, start=start, end=end, sequence_length=1048576
                )
            )
            covered_until = end - 131072
    return requests


def _validate_region_edge_axes(
    edges: pd.DataFrame, features: dict[str, np.ndarray]
) -> None:
    """Require valid region and gene indices for every cis edge."""
    for column, feature in (("region", "edge_regions"), ("gene", "edge_genes")):
        if not np.array_equal(edges[column], features[feature]):
            raise ValueError("Cis table and feature row order differ")


def _validate_occupancy_axes(
    features: dict[str, np.ndarray], occupancy: pd.DataFrame
) -> None:
    """Require occupancy measurements to align with regions and proteins."""
    for column, feature in (("region", "occupancy_region"), ("gene", "occupancy_gene")):
        if not np.array_equal(occupancy[column], features[feature]):
            raise ValueError("Occupancy table and feature row order differ")


def _validate_fallback_edges(
    audit: pd.DataFrame,
    edges: pd.DataFrame,
    regions: pd.DataFrame,
    remove_edge: np.ndarray,
) -> None:
    """Check fallback promoter links against the recorded source audit."""
    for row in edges.loc[remove_edge].to_dict("records"):
        region, gene = regions.iloc[row["region"]], audit.iloc[row["gene"]]
        if (region.chr, region.start, region.end) != (
            gene.chr,
            gene.fallback_start,
            gene.fallback_end,
        ):
            raise ValueError("Refusing to remove a non-fallback region link")


def build_with_frozen_features(
    reference: Path, out: Path, normalization: Path, prior_root: Path
) -> None:
    """Prune fallback topology while retaining bit-identical surviving features.

    This matched experiment inherits FIT normalization, occupancy thresholds and
    occupancy membership from the parent. It does not refit after pruning nodes.
    """
    if reference.resolve() == out.resolve():
        raise ValueError("Output must not overwrite the reference assets")
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = reference / "asset_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    files = (
        "regulatory_features.npz",
        "regions.tsv.gz",
        "region_gene_edges.tsv.gz",
        "regulator_region_edges.tsv.gz",
        "abc_links_gene_universe.tsv.gz",
        "re2g_links_gene_universe.tsv.gz",
        "AG_request_manifest.json",
    )
    for filename in files:
        if sha256(reference / filename) != receipt["assets"][filename]:
            raise ValueError(f"Reference asset checksum mismatch: {filename}")

    with np.load(reference / "regulatory_features.npz") as archive:
        features = {name: archive[name] for name in archive.files}
    with np.load(normalization, allow_pickle=True) as archive:
        intervals = archive["intervals"].astype(str)
        fit_genes = archive["fit_rows"]
        if not np.array_equal(
            archive["hgnc_ids"].astype(str), features["hgnc_ids"].astype(str)
        ):
            raise ValueError("Reference gene order differs from cached TSS order")

    abc = pd.read_csv(
        reference / "abc_links_gene_universe.tsv.gz", sep="\t", low_memory=False
    )
    audit = select_fallback_promoters(
        abc, intervals, features["hgnc_ids"], features["names"]
    )
    regions = pd.read_csv(reference / "regions.tsv.gz", sep="\t")
    edges = pd.read_csv(reference / "region_gene_edges.tsv.gz", sep="\t")
    occupancy = pd.read_csv(reference / "regulator_region_edges.tsv.gz", sep="\t")
    if not np.array_equal(regions.region, np.arange(len(regions))):
        raise ValueError("Reference region IDs must be dense and ordered")
    _validate_region_edge_axes(edges, features)
    _validate_occupancy_axes(features, occupancy)

    # Only synthetic-only links may be removed. A shared coordinate remains if
    # any other gene or published ABC link still uses it.
    covered_genes = audit.loc[~audit.use_fallback, "gene"].to_numpy()
    remove_edge = edges.gene.isin(covered_genes).to_numpy() & (
        edges.published_abc.to_numpy() == 0
    )
    _validate_fallback_edges(audit, edges, regions, remove_edge)
    keep_edges = np.flatnonzero(~remove_edge)
    keep_regions = np.unique(edges.region.to_numpy()[keep_edges])
    remap = np.full(len(regions), -1, dtype=np.int64)
    remap[keep_regions] = np.arange(len(keep_regions))
    keep_occupancy = np.flatnonzero(remap[occupancy.region.to_numpy()] >= 0)

    mapping = pd.DataFrame(
        dict(parent_region=keep_regions, region=np.arange(len(keep_regions)))
    )
    regions = regions.iloc[keep_regions].copy()
    regions["region"] = remap[regions.region]
    edges = edges.iloc[keep_edges].copy()
    edges["region"] = remap[edges.region]
    occupancy = occupancy.iloc[keep_occupancy].copy()
    occupancy["region"] = remap[occupancy.region]

    for name in ("profiles", "availability", "measured"):
        features[name] = features[name][keep_regions]
    features["edge_features"] = features["edge_features"][keep_edges]
    features["occupancy_profiles"] = features["occupancy_profiles"][keep_occupancy]
    features["edge_regions"] = edges.region.to_numpy(np.int64)
    features["edge_genes"] = edges.gene.to_numpy(np.int64)
    features["occupancy_region"] = occupancy.region.to_numpy(np.int64)
    features["occupancy_gene"] = occupancy.gene.to_numpy(np.int64)
    features["region_fit"] = np.unique(
        edges.loc[edges.gene.isin(fit_genes), "region"]
    ).astype(np.int64)
    np.savez_compressed(out / "regulatory_features.npz", **features)

    for filename, frame in (
        ("regions.tsv.gz", regions),
        ("region_gene_edges.tsv.gz", edges),
        ("regulator_region_edges.tsv.gz", occupancy),
        ("promoter_selection.tsv.gz", audit),
        ("region_id_map.tsv.gz", mapping),
    ):
        frame.to_csv(out / filename, sep="\t", index=False)
    for filename in (
        "abc_links_gene_universe.tsv.gz",
        "re2g_links_gene_universe.tsv.gz",
    ):
        shutil.copy2(reference / filename, out / filename)
    shutil.copy2(receipt_path, out / "parent_asset_receipt.json")

    pending = regions.loc[
        ~regions.AG_available, ["region", "chr", "profile_start", "profile_end"]
    ]
    pending.to_csv(out / "AG_missing_regions.tsv.gz", sep="\t", index=False)
    request_manifest = json.loads((reference / "AG_request_manifest.json").read_text())
    request_manifest["requests"] = pending_requests(pending)
    write_json(out / "AG_request_manifest.json", request_manifest)

    targets = defaultdict(set)
    for row in edges.to_dict("records"):
        targets[row["region"]].add(row["gene"])
    implied = {
        (int(row["gene"]), target)
        for row in occupancy.to_dict("records")
        for target in targets[row["region"]]
        if target != row["gene"]
    }
    gene_axis = {
        value: index for index, value in enumerate(features["hgnc_ids"].astype(str))
    }
    with np.load(prior_root / "features.npz", allow_pickle=True) as archive:
        prior_axis = np.asarray(
            [gene_axis[value] for value in archive["hgnc_ids"].astype(str)]
        )
    with np.load(prior_root / "relations.npz") as archive:
        curated = {
            tuple(pair)
            for relation in ("grn_activation", "grn_repression", "grn_unsigned")
            for pair in prior_axis[archive[relation]].T
        }

    coverage = dict(receipt["coverage"])
    coverage.update(
        regions=len(regions),
        region_gene_edges=len(edges),
        regulator_region_edges=len(occupancy),
        AG_cached_regions=int(regions.AG_available.sum()),
        AG_missing_regions=len(pending),
        AG_available_region_gene_edges=int(
            features["availability"][features["edge_regions"]].sum()
        ),
        AG_missing_request_windows=len(request_manifest["requests"]),
        connected_regulators=int(occupancy.gene.nunique()),
        implied_regulator_gene_pairs=len(implied),
        implied_pairs_outside_curated=len(implied - curated),
        target_genes_with_occupancy=len({gene for _, gene in implied}),
        ccre_supported_regions=int(regions.ccre_overlap.sum()),
        profile_shape=list(features["profiles"].shape),
        standardized_abs_max=float(np.abs(features["profiles"]).max()),
    )
    summary = dict(
        rule="Same gene and chromosome; ABC isSelfPromoter; start <= cached TSS < end",
        genes_with_covering_ABC_self_promoter=int((~audit.use_fallback).sum()),
        fallback_promoters_retained=int(audit.use_fallback.sum()),
        synthetic_gene_links_removed=int(remove_edge.sum()),
        region_nodes_removed=len(remap) - len(keep_regions),
        occupancy_links_removed=receipt["coverage"]["regulator_region_edges"]
        - len(occupancy),
        all_published_ABC_links_preserved=True,
        surviving_features="Exact parent array slices; no normalization or occupancy-threshold refit",
    )
    write_json(out / "promoter_dedup_summary.json", summary)
    result = dict(receipt)
    result.update(
        coverage=coverage,
        promoter_selection=summary,
        normalization="Inherited parent FIT normalization and occupancy thresholds; surviving features unchanged",
        parent=dict(
            path=str(reference),
            asset_receipt_sha256=sha256(receipt_path),
            cache_coordinate_sha256=sha256(normalization),
        ),
    )
    result["assets"] = {
        path.name: sha256(path)
        for path in sorted(out.iterdir())
        if path.is_file() and path.name != "asset_receipt.json"
    }
    write_json(out / "asset_receipt.json", result)
    print("PROMOTER_DEDUP", json.dumps(summary), flush=True)
    print("COVERAGE", json.dumps(coverage), flush=True)
