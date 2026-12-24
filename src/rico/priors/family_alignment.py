"""Canonical, split-safe alignment of fitted Family coordinates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict

import torch

from rico.identifiers import GeneCatalog


class FamilyCoordinates(TypedDict):
    family: torch.Tensor
    hgnc_ids: list[str]
    fit_hgnc_ids: list[str]


def _align_coordinates(
    payload: FamilyCoordinates,
    split_symbols: Mapping[str, Sequence[str]],
    catalog: GeneCatalog,
) -> tuple[dict[str, torch.Tensor], dict[str, list[str]]]:
    """Resolve each distinct query using its canonical identity."""
    ids = payload["hgnc_ids"]
    values = payload["family"]
    if (
        len(ids) != len(set(ids))
        or values.ndim != 2
        or values.shape[0] != len(ids)
        or values.shape[1] not in (64, 128)
    ):
        raise ValueError("Family requires unique canonical rows and 64 or 128 columns")
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite Family values")
    labels = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    known = {gene.hgnc_id for gene in catalog.genes}
    if not set(ids) <= known:
        raise ValueError("Unknown canonical Family identities")
    lookup = {h: i for i, h in enumerate(ids)}
    canonical = {
        s: [labels[name.casefold()] for name in names]
        for s, names in split_symbols.items()
    }
    flattened = [h for rows in canonical.values() for h in rows]
    if len(flattened) != len(set(flattened)):
        raise ValueError("Repeated or overlapping query identities")
    missing = set(flattened) - set(lookup)
    if missing:
        raise ValueError(f"Missing frozen query identities: {sorted(missing)[:8]}")
    aligned = {
        s: values[[lookup[h] for h in rows]].clone() for s, rows in canonical.items()
    }
    return aligned, canonical


def align_family(
    payload: FamilyCoordinates,
    split_symbols: Mapping[str, Sequence[str]],
    catalog: GeneCatalog,
    *,
    supervised_partition: str,
    scale: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, list[str]]]:
    if not 0 < scale < float("inf"):
        raise ValueError("Family scale must be positive and finite")
    if supervised_partition not in split_symbols:
        raise ValueError("The supervised partition is absent from the split")
    aligned, canonical = _align_coordinates(payload, split_symbols, catalog)
    fit_ids = payload["fit_hgnc_ids"]
    if len(fit_ids) != len(set(fit_ids)) or set(canonical[supervised_partition]) != set(
        fit_ids
    ):
        raise ValueError(
            "Supervised Family FIT membership differs from the declared supervised partition"
        )
    return {s: values * scale for s, values in aligned.items()}, canonical


def align_transferred_family(
    payload: FamilyCoordinates,
    split_symbols: Mapping[str, Sequence[str]],
    catalog: GeneCatalog,
    *,
    scale_floor: float = 1e-6,
) -> tuple[dict[str, torch.Tensor], dict[str, list[str]], torch.Tensor, torch.Tensor]:
    """Align source-frozen queries; only target FIT determines scaling."""
    if set(split_symbols) != {"fit", "tune", "hold"} or not split_symbols["fit"]:
        raise ValueError("Transfer requires a nonempty target FIT partition")
    if not 0 < scale_floor < float("inf"):
        raise ValueError("Transfer scale floor must be positive and finite")
    source_fit = payload["fit_hgnc_ids"]
    if not source_fit or len(source_fit) != len(set(source_fit)):
        raise ValueError("Source FIT identities must be explicit and unique")
    if not set(source_fit) <= set(payload["hgnc_ids"]):
        raise ValueError("Source FIT identities must belong to frozen coordinates")
    aligned, canonical = _align_coordinates(payload, split_symbols, catalog)
    mean = aligned["fit"].mean(0)
    scale = aligned["fit"].std(0, unbiased=False).clamp_min(scale_floor)
    normalized = {s: (values - mean) / scale for s, values in aligned.items()}
    if not all(torch.isfinite(values).all() for values in normalized.values()):
        raise ValueError("Nonfinite standardized transfer queries")
    return normalized, canonical, mean, scale
