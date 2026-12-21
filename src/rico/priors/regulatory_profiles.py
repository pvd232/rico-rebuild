"""Join original AlphaGenome responses and fit MIL regulatory evidence statistics."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from rico.domain.mil.serialization import file_sha256
from rico.files import BinaryInput, open_binary

PINNED_CACHE = {
    "region_profiles.npz": "7c1b0d232fa92c8212f42785e5303c74a2ac849f13f1be69d6196fd307b4f8bf",
    "K562_metadata.json": "2d57c16783e68e9332a4cbc28e9daeb16dab0763940a3ba825ec4d351eeead76",
    "K562_binding_mapping.json": "0bf5b55880dac7dbfde63c26c4b90b7ac82f552604ac416fc09bb2008e67d6fb",
}
ASSAY_CONTEXTS = (
    "no_modification_label",
    "CRISPR_insertion_label",
    "stable_expression_label",
)


def standardize_profiles(
    raw: NDArray[Any], fit_regions: NDArray[Any]
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Fit each track's log-profile mean and scale on FIT-linked regions only."""
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("AG profiles must be finite and nonnegative")
    logged = np.log1p(raw)
    mean = logged[fit_regions].mean(axis=(0, 2))
    deviation = logged[fit_regions].std(axis=(0, 2))
    positive = deviation[deviation > 1e-8]
    floor = max(1e-6, 0.01 * float(np.median(positive))) if len(positive) else 1e-6
    scale = np.maximum(deviation, floor)
    return (
        ((logged - mean[None, :, None]) / scale[None, :, None]).astype(np.float32),
        mean,
        scale,
    )


def load_aligned_cache(
    cache: Mapping[str, Path | BinaryInput], regions: pd.DataFrame
) -> tuple[NDArray[Any], NDArray[Any], list[str]]:
    """Verify original cache bytes and join profiles through genomic coordinates."""
    for filename, expected in PINNED_CACHE.items():
        if file_sha256(cache[filename]) != expected:
            raise ValueError(f"Fresh AG cache checksum mismatch: {filename}")
    metadata = json.loads(cache["K562_metadata.json"].read_bytes())
    with (
        open_binary(cache["region_profiles.npz"]) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        lookup = {
            (str(chromosome), int(start), int(end)): index
            for index, (chromosome, (start, end)) in enumerate(
                zip(archive["chromosomes"], archive["element_bounds"], strict=True)
            )
        }
        if len(lookup) != len(archive["region_ids"]):
            raise ValueError("AG cache contains duplicate coordinate identities")
        rows = [
            lookup[(str(row["chr"]), int(row["start"]), int(row["end"]))]
            for row in regions.to_dict("records")
        ]
        expected_names = [
            track["name"]
            for group in ("atac", "chip_histone", "chip_tf")
            for track in metadata["outputs"][group]["tracks"]
        ]
        if not np.array_equal(archive["channel_names"], expected_names):
            raise ValueError("AG channel order differs from archived metadata")
        if not np.array_equal(
            archive["context_bounds"][rows], regions[["profile_start", "profile_end"]]
        ):
            raise ValueError("AG context coordinates differ from the region table")
        context = archive["raw_context_profiles"][rows]
        element = archive["raw_element_profiles"][rows]
    if context.shape[1:] != (317, 16) or element.shape != context.shape:
        raise ValueError(
            "Expected aligned ATAC1/histone10/binding306 with 16 bins per view"
        )
    return context, element, expected_names


def occupancy_evidence(
    raw_element: NDArray[Any],
    element: NDArray[Any],
    context: NDArray[Any],
    fit_regions: NDArray[Any],
    mapping: dict[str, Any],
    gene_ids: NDArray[Any],
) -> tuple[pd.DataFrame, NDArray[Any], NDArray[Any], dict[str, float], int]:
    """Discover occupancy from FIT thresholds and pool regulator-specific assay contexts."""
    axis = {value: index for index, value in enumerate(gene_ids.astype(str))}
    tracks_by_gene = defaultdict(list)
    for track in mapping["tracks"]:
        if track["hgnc_id"] in axis:
            if track["assay_context_from_current_metadata"] not in ASSAY_CONTEXTS:
                raise ValueError("Unrecognized current assay context")
            tracks_by_gene[axis[track["hgnc_id"]]].append(track)

    rows: list[tuple[int, int, float]] = []
    thresholds: dict[str, float] = {}
    for gene, tracks in sorted(tracks_by_gene.items()):
        channels = np.asarray([track["channel"] for track in tracks], dtype=np.int64)
        # Only element-overlapping bins discover an occupancy edge. Context
        # features may subsequently modulate its gate, but cannot create it.
        peak = raw_element[:, 11 + channels].mean(axis=1).max(axis=1)
        threshold = max(1e-8, float(np.quantile(peak[fit_regions], 0.95)))
        thresholds[str(gene)] = threshold
        rows.extend(
            (gene, int(region), float(peak[region]))
            for region in np.flatnonzero(peak >= threshold)
        )
    occupied = pd.DataFrame(
        rows, columns=pd.Index(["gene", "region", "raw_peak_binding"])
    )
    element_binding = np.zeros((len(occupied), 51), np.float32)
    context_binding = np.zeros((len(occupied), 48), np.float32)
    for gene, tracks in sorted(tracks_by_gene.items()):
        positions = np.flatnonzero(occupied.gene.to_numpy() == gene)
        regions = occupied.region.to_numpy(dtype=np.int64)[positions]
        for category, label in enumerate(ASSAY_CONTEXTS):
            channels = [
                track["channel"]
                for track in tracks
                if track["assay_context_from_current_metadata"] == label
            ]
            if not channels:
                continue
            span = slice(category * 16, (category + 1) * 16)
            element_binding[positions, span] = element[regions][
                :, 11 + np.asarray(channels, dtype=np.int64)
            ].mean(axis=1)
            context_binding[positions, span] = context[regions][
                :, 11 + np.asarray(channels, dtype=np.int64)
            ].mean(axis=1)
            element_binding[positions, 48 + category] = 1.0
    return occupied, element_binding, context_binding, thresholds, len(tracks_by_gene)
