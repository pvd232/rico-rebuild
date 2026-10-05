"""Build element/context evidence from the pinned, complete K562 AG cache.

Input topology must already use ABC-aware fallback selection. No response labels
enter this builder. Only regions linked to FIT genes fit feature statistics and
the occupancy discovery thresholds.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from rico.priors.regulatory_profiles import (
    ASSAY_CONTEXTS,
    PINNED_CACHE,
    load_aligned_cache,
    occupancy_evidence,
    standardize_profiles,
)
from tools.mil_regulatory_promoters import sha256, write_json


def main(args: argparse.Namespace) -> None:
    """Combine retained topology and original tracks using FIT-only statistics."""
    if args.out.resolve() in (args.topology.resolve(), args.ag_cache.resolve()):
        raise ValueError("Write evidence assets to a new directory")
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((args.topology / "asset_receipt.json").read_text())
    if "promoter_selection" not in receipt:
        raise ValueError("Deduplicated topology is required")
    for filename, expected in receipt["assets"].items():
        if sha256(args.topology / filename) != expected:
            raise ValueError(f"Topology checksum mismatch: {filename}")
        shutil.copy2(args.topology / filename, args.out / filename)
    shutil.copy2(
        args.topology / "asset_receipt.json",
        args.out / "deduplicated_asset_receipt.json",
    )
    regions = pd.read_csv(args.topology / "regions.tsv.gz", sep="\t")
    edges = pd.read_csv(args.topology / "region_gene_edges.tsv.gz", sep="\t")
    with np.load(args.topology / "regulatory_features.npz") as archive:
        features = {name: archive[name] for name in archive.files}
    fit_regions = features["region_fit"]
    raw_context, raw_element, names = load_aligned_cache(
        {name: args.ag_cache / name for name in PINNED_CACHE}, regions
    )
    context, context_mean, context_std = standardize_profiles(raw_context, fit_regions)
    element, element_mean, element_std = standardize_profiles(raw_element, fit_regions)
    mapping = json.loads((args.ag_cache / "K562_binding_mapping.json").read_text())
    occupancy, element_binding, context_binding, thresholds, tracked = (
        occupancy_evidence(
            raw_element, element, context, fit_regions, mapping, features["hgnc_ids"]
        )
    )

    length = np.log1p((regions.end - regions.start).to_numpy(np.float32))
    length_mean, length_std = (
        length[fit_regions].mean(),
        max(float(length[fit_regions].std()), 1e-6),
    )
    features.update(
        profiles=context,
        element_profiles=element,
        availability=np.ones(len(regions), bool),
        occupancy_gene=occupancy.gene.to_numpy(np.int64),
        occupancy_region=occupancy.region.to_numpy(np.int64),
        occupancy_profiles=element_binding,
        context_occupancy_profiles=context_binding,
        region_log_length=((length - length_mean) / length_std).astype(np.float32),
        normalization_mean=context_mean,
        normalization_std=context_std,
        element_normalization_mean=element_mean,
        element_normalization_std=element_std,
        region_length_mean=np.asarray(length_mean),
        region_length_std=np.asarray(length_std),
    )
    np.savez_compressed(args.out / "regulatory_features.npz", **features)
    regions = regions.rename(
        columns={
            "AG_available": "legacy_AG_available",
            "cache_gene_index": "legacy_cache_gene_index",
        }
    )
    regions["AG_available"] = True
    regions.to_csv(args.out / "regions.tsv.gz", sep="\t", index=False)
    occupancy.to_csv(args.out / "regulator_region_edges.tsv.gz", sep="\t", index=False)
    regions.iloc[:0][["region", "chr", "profile_start", "profile_end"]].to_csv(
        args.out / "AG_missing_regions.tsv.gz", sep="\t", index=False
    )
    write_json(
        args.out / "AG_request_manifest.json",
        dict(
            status="complete_from_pinned_cache", requests=[], model_version="ALL_FOLDS"
        ),
    )
    for filename in (*PINNED_CACHE.keys(), "acquisition_summary.json"):
        if filename != "region_profiles.npz":
            shutil.copy2(args.ag_cache / filename, args.out / filename)

    targets = defaultdict(set)
    for row in edges.to_dict("records"):
        targets[row["region"]].add(row["gene"])
    implied = {
        (int(row["gene"]), target)
        for row in occupancy.to_dict("records")
        for target in targets[row["region"]]
        if target != row["gene"]
    }
    axis = {
        value: index for index, value in enumerate(features["hgnc_ids"].astype(str))
    }
    with np.load(args.gene_prior / "features.npz", allow_pickle=True) as archive:
        prior_axis = np.asarray(
            [axis[value] for value in archive["hgnc_ids"].astype(str)]
        )
    with np.load(args.gene_prior / "relations.npz") as archive:
        curated = {
            tuple(pair)
            for relation in ("grn_activation", "grn_repression", "grn_unsigned")
            for pair in prior_axis[archive[relation]].T
        }
    coverage = dict(receipt["coverage"])
    coverage.update(
        AG_cached_regions=len(regions),
        AG_missing_regions=0,
        AG_missing_request_windows=0,
        AG_available_region_gene_edges=len(edges),
        regulator_region_edges=len(occupancy),
        tracked_regulators=tracked,
        connected_regulators=int(occupancy.gene.nunique()),
        implied_regulator_gene_pairs=len(implied),
        implied_pairs_outside_curated=len(implied - curated),
        target_genes_with_occupancy=len({gene for _, gene in implied}),
        profile_shape=list(context.shape),
        element_profile_shape=list(element.shape),
        standardized_abs_max=float(max(np.abs(context).max(), np.abs(element).max())),
        broader_AG_fetched=True,
        current_cache_API_revision="ALL_FOLDS; immutable returned arrays pinned",
    )
    receipt.update(
        schema="rico.regulatory_element_context.v2",
        coverage=coverage,
        track_names=names,
        AG_cache=dict(
            path=str(args.ag_cache), files=PINNED_CACHE, model_version="ALL_FOLDS"
        ),
        normalization="Separate context/element log1p per-track FIT-region moments; 1% median std floor; no clipping. Measured/cis normalizers inherited.",
        occupancy_rule="Element-only 16-bin raw peak >= regulator FIT-region 95th percentile; unsigned candidate support, not causal evidence",
        occupancy_thresholds=thresholds,
        assay_contexts=ASSAY_CONTEXTS,
        evidence_semantics=dict(
            element="Actual annotated interval",
            context="2048 bp centered on element; not a disjoint flank",
            chip_resolution="128 bp piecewise-constant native bins; overlap-weighted pooling does not increase resolution",
            changes_from_parent="Complete fresh AG model/context, element-boundary discovery, FIT normalization and current assay labels",
        ),
        feature_statistics={
            key: dict(
                shape=list(features[key].shape),
                rms=float(np.sqrt(np.mean(features[key].astype(np.float64) ** 2))),
                abs_max=float(np.abs(features[key]).max()),
            )
            for key in (
                "profiles",
                "element_profiles",
                "occupancy_profiles",
                "context_occupancy_profiles",
            )
        },
    )
    receipt["assets"] = {
        path.name: sha256(path)
        for path in sorted(args.out.iterdir())
        if path.is_file() and path.name != "asset_receipt.json"
    }
    write_json(args.out / "asset_receipt.json", receipt)
    print(
        json.dumps(
            dict(coverage=coverage, feature_statistics=receipt["feature_statistics"])
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology", type=Path, required=True)
    parser.add_argument("--ag-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--gene-prior",
        type=Path,
        default=Path(
            "/home/machina/rico-controlstate-stopping-experiment/direct_mil_identity/sources_v1"
        ),
    )
    main(parser.parse_args())
