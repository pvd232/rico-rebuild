"""Canonical, split-safe alignment of fitted Family64 coordinates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict

import torch

from rico.identifiers import GeneCatalog


class FamilyCoordinates(TypedDict):
    family: torch.Tensor
    hgnc_ids: list[str]
    fit_hgnc_ids: list[str]


def align_family64(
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
    ids = payload["hgnc_ids"]
    values = payload["family"]
    if (
        len(ids) != len(set(ids))
        or values.ndim != 2
        or values.shape[0] != len(ids)
        or values.shape[1] not in (64, 128)
    ):
        raise ValueError(
            "Family64 requires unique canonical rows and 64 or 128 columns"
        )
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite Family64 values")
    labels = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    known = {gene.hgnc_id for gene in catalog.genes}
    if not set(ids) <= known:
        raise ValueError("Unknown canonical Family64 identities")
    lookup = {h: i for i, h in enumerate(ids)}
    canonical = {
        s: [labels[name.casefold()] for name in names]
        for s, names in split_symbols.items()
    }
    flattened = [h for rows in canonical.values() for h in rows]
    if len(flattened) != len(set(flattened)):
        raise ValueError("Repeated or overlapping query identities")
    fit_ids = payload["fit_hgnc_ids"]
    if len(fit_ids) != len(set(fit_ids)) or set(canonical[supervised_partition]) != set(
        fit_ids
    ):
        raise ValueError(
            "Supervised Family64 FIT membership differs from the declared supervised partition"
        )
    aligned = {
        s: values[[lookup[h] for h in rows]].clone() * scale
        for s, rows in canonical.items()
    }
    return aligned, canonical
