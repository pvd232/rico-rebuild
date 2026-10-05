"""Build coordinate-resolved K562 regulatory assets without response labels.

Published ABC links are the first graph's distal topology. rE2G is archived as
separate externally supervised evidence, not silently mixed into ABC. Cached AG
coverage and the exact outstanding prediction intervals are recorded explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tools.mil_regulatory_promoters import (
    build_region_topology,
    build_with_frozen_features,
)

ROOT = Path("/home/machina/rico-controlstate-stopping-experiment")
PREVIOUS = ROOT / "direct_mil_ag_relations/36642732215-1/assets"
AG = ROOT / "direct_mil_gap/modern_descriptor_sources/alphagenome_raw.npz"
AG_SHA = "e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3"
HGNC = (
    ROOT
    / "graph_context_prior_recovery/36095850817/payloads/54b5b60ab82d1640a66e98fb4eec2f30ba5807c2d5c684150f17f72554cd39aa/hgnc_complete_set.json"
)
SOURCES = {"abc": "ENCFF431MXT", "re2g": "ENCFF269DKY", "ccre": "ENCFF286VQG"}


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def digest(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source(folder: Path, accession: str) -> tuple[Path, dict[str, Any]]:
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / (accession + ".json")
    if not meta.exists():
        req = urllib.request.Request(
            "https://www.encodeproject.org/files/" + accession + "/?format=json",
            headers={
                "Accept": "application/json",
                "User-Agent": "rico-regulatory-graph/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            write(meta, json.load(response))
    item = json.loads(meta.read_text())
    if item["assembly"] != "GRCh38" or item["status"] != "released":
        raise ValueError(accession)
    path = folder / (accession + ".bed.gz")
    if not path.exists():
        tmp = path.with_suffix(".partial")
        urllib.request.urlretrieve("https://www.encodeproject.org" + item["href"], tmp)
        tmp.rename(path)
    if digest(path, "md5") != item["md5sum"]:
        raise ValueError(accession + " download checksum")
    return path, dict(
        accession=accession,
        assembly=item["assembly"],
        url="https://www.encodeproject.org" + item["href"],
        aliases=item.get("aliases", []),
        bytes=path.stat().st_size,
        md5=item["md5sum"],
        sha256=digest(path),
    )


def _load_regulatory_topology(
    args: argparse.Namespace, files: dict[str, Path]
) -> tuple[
    pd.DataFrame,
    dict[str, int],
    dict[str, Any],
    set[int],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    pd.DataFrame,
    Callable[[str, str | None], str | None],
]:
    """Resolve gene identities and align source links with cached intervals."""
    norm = np.load(PREVIOUS / "ag_normalization.npz", allow_pickle=True)
    ids = norm["hgnc_ids"].astype(str)
    names = norm["names"].astype(str)
    intervals = norm["intervals"].astype(str)
    fit = norm["fit_rows"]
    fit_set = set(fit.tolist())
    axis = {v: i for i, v in enumerate(ids)}
    docs = json.loads(HGNC.read_text())["response"]["docs"]
    aliases = defaultdict(set)
    exact = {d["symbol"]: d["hgnc_id"] for d in docs}
    ensembl = {
        d.get("ensembl_gene_id"): d["hgnc_id"] for d in docs if d.get("ensembl_gene_id")
    }
    pinned = dict(zip(names, ids))
    for d in docs:
        for name in d.get("alias_symbol", []) + d.get("prev_symbol", []):
            aliases[name].add(d["hgnc_id"])

    def resolve(name: str, ens: str | None = None) -> str | None:
        if ens and str(ens).split(".")[0] in ensembl:
            return ensembl[str(ens).split(".")[0]]
        if name in exact:
            return exact[name]
        if name in pinned:
            return pinned[name]
        return next(iter(aliases[name])) if len(aliases[name]) == 1 else None

    tables = {}
    for label in ("abc", "re2g"):
        frame = pd.read_csv(files[label], sep="\t", low_memory=False).rename(
            columns={"#chr": "chr"}
        )
        ecol = "TargetGeneEnsembl_ID" if label == "abc" else "TargetGeneEnsemblID"
        frame = frame.assign(
            hgnc_id=np.asarray(
                [
                    resolve(str(n), str(e))
                    for n, e in zip(frame.TargetGene, frame[ecol])
                ],
                dtype=object,
            )
        )
        frame = frame[frame.hgnc_id.isin(axis)].copy()
        frame["gene_index"] = frame.hgnc_id.map(axis)
        frame.to_csv(
            args.out / (label + "_links_gene_universe.tsv.gz"), sep="\t", index=False
        )
        tables[label] = frame
    abc = tables["abc"]
    re2g = tables["re2g"]
    # Coordinate concordance is a necessary input contract, not a model test.
    centers = np.asarray([int(v[1]) + 8192 for v in intervals])
    matched = abc[abc.isSelfPromoter.astype(str).str.upper() == "TRUE"]
    distances = np.abs(
        matched.TargetGeneTSS.to_numpy() - centers[matched.gene_index.to_numpy()]
    )
    coordinate = dict(
        annotation_assembly="GRCh38",
        cache_interval_widths=sorted(set(int(v[2]) - int(v[1]) for v in intervals)),
        self_promoter_rows=len(matched),
        TSS_offset_quantiles=np.quantile(distances, [0, 0.5, 0.9, 0.99, 1]).tolist(),
        fraction_TSS_within_1000bp=float((distances <= 1000).mean()),
    )
    if coordinate["fraction_TSS_within_1000bp"] < 0.8:
        write(args.out / "coordinate_issue.json", coordinate)
        raise ValueError(
            "Cache/TSS coordinate discordance; do not join regulatory tracks"
        )
    return abc, axis, coordinate, fit_set, ids, intervals, names, re2g, resolve


def _align_regulatory_regions(
    edges: pd.DataFrame,
    files: dict[str, Path],
    fit_set: set[int],
    intervals: np.ndarray,
    regions: list[tuple[str, int, int]],
    rframe: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assign regions to enclosing measured intervals and FIT coverage."""
    cache_by_chr = defaultdict(list)
    for i, iv in enumerate(intervals):
        cache_by_chr[iv[0]].append((i, int(iv[1]), int(iv[2])))
    assigned: np.ndarray = np.full(len(regions), -1, np.int64)
    for row in rframe.to_dict("records"):
        candidates = [
            (abs((s + e) / 2 - row["center"]), i)
            for i, s, e in cache_by_chr[row["chr"]]
            if s <= row["profile_start"] and e >= row["profile_end"]
        ]
        if candidates:
            assigned[row["region"]] = min(candidates)[1]
    rframe["cache_gene_index"] = assigned
    rframe["AG_available"] = assigned >= 0
    fit_regions = np.array(
        sorted(set(edges.loc[edges.gene.isin(fit_set), "region"])), np.int64
    )
    fit_covered = fit_regions[assigned[fit_regions] >= 0]
    # cCRE overlap annotates biological support; it does not assign a target gene.
    ccre = pd.read_csv(
        files["ccre"], sep="\t", header=None, dtype={0: str}, low_memory=False
    )
    ccre_by_chr = {
        str(chrom): x.iloc[:, 1:3].astype(np.int64).to_numpy()
        for chrom, x in ccre.groupby(0)
    }
    overlap: np.ndarray = np.zeros(len(regions), bool)
    for row in rframe.to_dict("records"):
        v = ccre_by_chr.get(row["chr"])
        if v is not None:
            overlap[row["region"]] = bool(
                ((v[:, 0] < row["end"]) & (v[:, 1] > row["start"])).any()
            )
    rframe["ccre_overlap"] = overlap
    measured = (
        edges.groupby("region")[["dhs", "h3k27ac", "measured_present"]]
        .max()
        .reindex(range(len(regions)))
        .fillna(0)
        .to_numpy(np.float32)
    )
    return assigned, fit_covered, fit_regions, measured, overlap


def _write_missing_region_requests(
    args: argparse.Namespace, rframe: pd.DataFrame
) -> list[dict[str, Any]]:
    """Record uncovered regions for additional profile acquisition."""
    pending = rframe[~rframe.AG_available][
        ["region", "chr", "profile_start", "profile_end"]
    ].copy()
    pending.to_csv(args.out / "AG_missing_regions.tsv.gz", sep="\t", index=False)
    requests = []
    for chrom, block in pending.groupby("chr"):
        centers_missing = np.sort(
            ((block.profile_start + block.profile_end) // 2).unique()
        )
        covered_until = -1
        for center in centers_missing:
            if center + 1024 <= covered_until:
                continue
            start = max(0, int(center) - 131072)
            end = start + 1048576
            requests.append(
                dict(chromosome=chrom, start=start, end=end, sequence_length=1048576)
            )
            covered_until = end - 131072
    write(
        args.out / "AG_request_manifest.json",
        dict(
            assembly="GRCh38",
            ontology="EFO:0002067",
            requests=requests,
            output_types=["ATAC", "CHIP_HISTONE", "CHIP_TF"],
            model_version=None,
            status="credentials_required",
            instruction="Pin the actual API model and channel metadata; do not splice current channel ordering into the legacy cache. Regenerate a coherent comparison cache for all selected regions.",
        ),
    )
    return requests


def _compile_occupancy_profiles(
    assigned: np.ndarray,
    axis: dict[str, int],
    fit_covered: np.ndarray,
    ids: np.ndarray,
    profile: np.ndarray,
    z: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, pd.DataFrame, dict[int, list[int]]]:
    """Threshold measured occupancy using FIT regions and pool spatial features."""
    channels = json.loads((PREVIOUS / "channels.json").read_text())
    protein_channels = defaultdict(list)
    for row in channels:
        if row["used"] and row["hgnc_id"] in axis:
            protein_channels[axis[row["hgnc_id"]]].append(row["channel"])
    # Fixed discovery rule: above the regulator's 95th percentile in FIT-linked
    # regions. Cached 128-bp track magnitudes are not per-base fold enrichment. This is a
    # candidate rule, not a p-value or an inferred causal/regulatory sign.
    occupancy = []
    occ_threshold = {}
    for gene, chs in sorted(protein_channels.items()):
        signal = profile[:, 11 + np.asarray(chs)].mean(axis=1).max(axis=-1)
        threshold = max(1e-8, float(np.quantile(signal[fit_covered], 0.95)))
        occ_threshold[str(gene)] = threshold
        for rid in np.flatnonzero((assigned >= 0) & (signal >= threshold)):
            occupancy.append((gene, int(rid), float(signal[rid])))
    occupied = pd.DataFrame(occupancy, columns=["gene", "region", "raw_peak_binding"])
    categories = ("no_modification_label", "CRISPR_insertion", "BAC_tagging")
    occupancy_profiles = np.zeros((len(occupied), 51), np.float32)
    for gene in sorted(protein_channels):
        rows = np.flatnonzero(occupied.gene.to_numpy() == gene)
        rids = occupied.region.to_numpy()[rows]
        for ci, category in enumerate(categories):
            chs = [
                row["channel"]
                for row in channels
                if row["used"]
                and row["hgnc_id"] == ids[gene]
                and row["assay_context"] == category
            ]
            if chs:
                occupancy_profiles[rows, ci * 16 : (ci + 1) * 16] = z[rids][
                    :, 11 + np.asarray(chs)
                ].mean(1)
                occupancy_profiles[rows, 48 + ci] = 1
    return occ_threshold, occupancy_profiles, occupied, protein_channels


def main(args: argparse.Namespace) -> None:
    if args.frozen_feature_reference is not None:
        build_with_frozen_features(
            args.frozen_feature_reference,
            args.out,
            PREVIOUS / "ag_normalization.npz",
            ROOT / "direct_mil_identity/sources_v1",
        )
        return
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.out / "sources"
    files = {}
    receipts = {}
    for label, accession in SOURCES.items():
        files[label], receipts[label] = source(folder, accession)
        print("SOURCE", label, receipts[label]["bytes"], flush=True)
    abc, axis, coordinate, fit_set, ids, intervals, names, re2g, resolve = (
        _load_regulatory_topology(args, files)
    )

    regions, edges, promoter_audit = build_region_topology(abc, intervals, ids, names)
    promoter_audit.to_csv(args.out / "promoter_selection.tsv.gz", sep="\t", index=False)
    rframe = pd.DataFrame(regions, columns=["chr", "start", "end"])
    rframe.insert(0, "region", np.arange(len(regions)))
    rframe["center"] = ((rframe.start + rframe.end) // 2).astype(int)
    rframe["profile_start"] = rframe.center - 1024
    rframe["profile_end"] = rframe.center + 1024
    # Choose the most central enclosing cached interval; never choose by outcomes.
    assigned, fit_covered, fit_regions, measured, overlap = _align_regulatory_regions(
        edges, files, fit_set, intervals, regions, rframe
    )
    # Raw 16-bin spatial profiles; pooling uses genomic overlap on the cached grid.
    profile: np.ndarray = np.zeros((len(regions), 317, 16), np.float32)
    if digest(AG) != AG_SHA:
        raise ValueError("Cached AG identity")
    with np.load(AG, allow_pickle=True) as raw:
        ag_lookup = {
            resolve(v, None): i for i, v in enumerate(raw["genes"].astype(str))
        }
        cache_order = np.asarray([ag_lookup[v] for v in ids])
        groups = raw["feature_groups"].astype(str)
        all_values = raw["values"]
        atac = np.flatnonzero(groups == "alphagenome.ATAC")
        hist = np.flatnonzero(groups == "alphagenome.CHIP_HISTONE").reshape(10, 128)
        binding = np.flatnonzero(groups == "alphagenome.CHIP_TF").reshape(306, 128)
        pooled = np.concatenate(
            [
                all_values[:, atac].reshape(-1, 128, 128).mean(-1)[:, None, :],
                all_values[:, hist.reshape(-1)].reshape(-1, 10, 128),
                all_values[:, binding.reshape(-1)].reshape(-1, 306, 128),
            ],
            axis=1,
        )[cache_order]
        track_names = (
            ["ATAC"]
            + raw["track_names"].astype(str)[hist[:, 0]].tolist()
            + raw["track_names"].astype(str)[binding[:, 0]].tolist()
        )
        meta_value = raw["metadata_json"].item()
        raw_metadata = (
            meta_value if isinstance(meta_value, dict) else json.loads(meta_value)
        )
        del all_values
    for row in rframe[rframe.AG_available].to_dict("records"):
        ci = assigned[row["region"]]
        s = int(intervals[ci, 1])
        p = row["profile_start"] + 128 * np.arange(17)
        lo = s + 128 * np.arange(128)
        hi = lo + 128
        overlap_bins = (
            np.maximum(0, np.minimum(p[1:, None], hi) - np.maximum(p[:-1, None], lo))
            / 128.0
        )
        profile[row["region"]] = pooled[ci] @ overlap_bins.T
    if not np.isfinite(profile).all() or profile.min() < 0:
        raise ValueError("AG raw values invalid")
    logged = np.log1p(profile)
    mu = logged[fit_covered].mean(axis=(0, 2))
    sd = logged[fit_covered].std(axis=(0, 2))
    floor = max(1e-6, 0.01 * float(np.median(sd[sd > 1e-8])))
    scale = np.maximum(sd, floor)
    z = (logged - mu[None, :, None]) / scale[None, :, None]
    z[assigned < 0] = 0
    # Each modality has a separate encoder; no raw multiplication of assays.
    mlog = np.log1p(measured[:, :2])
    mfit = fit_regions[measured[fit_regions, 2] > 0]
    mmu = mlog[mfit].mean(0)
    msd = np.maximum(mlog[mfit].std(0), 1e-6)
    mz = (mlog - mmu) / msd
    mz[measured[:, 2] == 0] = 0
    occ_threshold, occupancy_profiles, occupied, protein_channels = (
        _compile_occupancy_profiles(assigned, axis, fit_covered, ids, profile, z)
    )
    eraw = np.stack(
        [
            np.log1p(edges.distance),
            np.log1p(edges.contact),
            edges.abc_score,
            edges.promoter,
            edges.contact_present,
            edges.published_abc,
        ],
        axis=1,
    ).astype(np.float32)
    emu = eraw[edges.gene.isin(fit_set)].mean(0)
    esd = np.maximum(eraw[edges.gene.isin(fit_set)].std(0), 1e-6)
    ez = (eraw - emu) / esd
    edges.to_csv(args.out / "region_gene_edges.tsv.gz", sep="\t", index=False)
    rframe.to_csv(args.out / "regions.tsv.gz", sep="\t", index=False)
    occupied.to_csv(args.out / "regulator_region_edges.tsv.gz", sep="\t", index=False)
    # Missing features stay explicitly masked. This manifest makes broader AG
    # acquisition resumable without inventing tracks or a model revision.
    requests = _write_missing_region_requests(args, rframe)
    np.savez_compressed(
        args.out / "regulatory_features.npz",
        profiles=z.astype(np.float32),
        availability=(assigned >= 0),
        measured=np.concatenate([mz, measured[:, 2:], overlap[:, None]], axis=1).astype(
            np.float32
        ),
        edge_features=ez,
        edge_regions=edges.region.to_numpy(np.int64),
        edge_genes=edges.gene.to_numpy(np.int64),
        occupancy_gene=occupied.gene.to_numpy(np.int64),
        occupancy_region=occupied.region.to_numpy(np.int64),
        occupancy_profiles=occupancy_profiles,
        region_fit=fit_regions,
        normalization_mean=mu,
        normalization_std=scale,
        measured_mean=mmu,
        measured_std=msd,
        edge_mean=emu,
        edge_std=esd,
        names=names,
        hgnc_ids=ids,
    )
    curated_path = ROOT / "direct_mil_identity/sources_v1/relations.npz"
    with np.load(
        ROOT / "direct_mil_identity/sources_v1/features.npz", allow_pickle=True
    ) as f:
        old_axis = np.asarray([axis[v] for v in f["hgnc_ids"].astype(str)])
    with np.load(curated_path) as f:
        curated = {
            tuple(v)
            for k in ("grn_activation", "grn_repression", "grn_unsigned")
            for v in old_axis[f[k]].T
        }
    targets = defaultdict(set)
    for row in edges.to_dict("records"):
        targets[row["region"]].add(row["gene"])
    implied = {
        (int(row["gene"]), g)
        for row in occupied.to_dict("records")
        for g in targets[row["region"]]
        if g != row["gene"]
    }
    coverage = dict(
        genes=len(names),
        regions=len(regions),
        region_gene_edges=len(edges),
        ABC_target_genes=int(abc.gene_index.nunique()),
        ABC_links=len(abc),
        rE2G_links_archived=len(re2g),
        rE2G_used_in_first_graph=False,
        AG_cached_regions=int((assigned >= 0).sum()),
        AG_missing_regions=int((assigned < 0).sum()),
        AG_available_region_gene_edges=int(
            (assigned[edges.region.to_numpy()] >= 0).sum()
        ),
        AG_missing_request_windows=len(requests),
        regulator_region_edges=len(occupied),
        tracked_regulators=len(protein_channels),
        connected_regulators=int(occupied.gene.nunique()),
        implied_regulator_gene_pairs=len(implied),
        implied_pairs_outside_curated=len(implied - curated),
        target_genes_with_occupancy=len({g for t, g in implied}),
        ccre_supported_regions=int(overlap.sum()),
        profile_shape=list(profile.shape),
        standardized_abs_max=float(np.abs(z).max()),
        current_cache_API_revision="unrecorded; immutable cache SHA pinned",
        broader_AG_fetched=False,
        no_TUNE_HOLD_response_labels_used=True,
        no_external_functional_labels_used_by_first_graph=True,
    )
    write(
        args.out / "asset_receipt.json",
        dict(
            coverage=coverage,
            coordinates=coordinate,
            sources=receipts,
            promoter_selection=dict(
                rule="Same gene and chromosome; ABC isSelfPromoter; start <= cached TSS < end",
                genes_with_covering_ABC_self_promoter=int(
                    (~promoter_audit.use_fallback).sum()
                ),
                fallback_promoters_retained=int(promoter_audit.use_fallback.sum()),
                all_published_ABC_links_preserved=True,
            ),
            AG_cache=dict(path=str(AG), sha256=AG_SHA, metadata=raw_metadata),
            track_names=track_names,
            normalization="FIT-linked regions only; log1p per-track moments, explicit missingness; no hard feature clipping",
            occupancy_thresholds=occ_threshold,
            occupancy_rule="Raw peak >= regulator FIT-region 95th percentile; discovery support only, not a p-value or fold-enrichment cutoff",
            assets={
                p.name: digest(p)
                for p in args.out.glob("*")
                if p.is_file() and p.name != "asset_receipt.json"
            },
        ),
    )
    print("COVERAGE", json.dumps(coverage), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--frozen-feature-reference",
        type=Path,
        help="Prune redundant fallback promoters while inheriting all surviving features and FIT normalization",
    )
    main(parser.parse_args())
