"""Fit the control predictor's separate biological coordinates on FIT responses."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.identifiers import load_gene_catalog
from rico.priors.supervised_family import fit_grouped

CONTROL_PRIOR_PENALTIES = {"ppi_spectral": 0.125, "grn_ppr_src": 1.0, "corum": 1.0}


def _annotation_rows(path: Path, canonical: list[str], order: list[int]) -> np.ndarray:
    """Select control query rows from the complete binary annotation matrix."""
    with np.load(path, allow_pickle=False) as archive:
        if archive["hgnc_ids"].astype(str).tolist() != canonical:
            raise ValueError("Control annotation axis differs from the catalog")
        matrix = archive["matrix"]
        if matrix.shape != (len(canonical), 6757) or not np.isin(matrix, (0, 1)).all():
            raise ValueError("Control annotations require all 6,757 binary columns")
        return matrix[order].astype(np.float32)


def _prior_rows(
    path: Path, name: str, canonical: list[str], identities: list[str]
) -> np.ndarray:
    """Join a canonical prior to perturbation rows without relying on file order."""
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["hgnc_ids"].astype(str).tolist()
        values = archive["E"]
        if len(ids) != len(set(ids)) or set(ids) != set(canonical):
            raise ValueError(f"Control {name} identities differ from the catalog")
        lookup = {identity: row for row, identity in enumerate(ids)}
        if values.ndim != 2 or len(values) != len(ids):
            raise ValueError(f"Control {name} matrix axis differs")
        return values[[lookup[identity] for identity in identities]]


def fit_control_family(
    *,
    memberships: Path,
    catalog_path: Path,
    main_family: Path,
    geometry: Path,
    partitions: PerturbationSplitOrder,
    priors: Mapping[str, Path],
    device: str,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Fit annotation, PPI, regulatory and CORUM blocks against the control target."""
    if set(priors) != set(CONTROL_PRIOR_PENALTIES):
        raise ValueError("Control Family64 requires PPI, regulatory and CORUM priors")
    catalog = load_gene_catalog(catalog_path)
    canonical = [gene.hgnc_id for gene in catalog.genes]
    main = torch.load(main_family, map_location="cpu", weights_only=True)
    if main["catalog_file_sha256"] != file_sha256(catalog_path):
        raise ValueError("Main and control catalogs differ")
    identities = main["hgnc_ids"]
    labels = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    expected = [
        labels[name.casefold()]
        for name in partitions.fit + partitions.tune + partitions.hold
    ]
    if identities != expected or len(set(identities)) != len(identities):
        raise ValueError("Control perturbation identities differ from the partition")
    row_by_id = {identity: row for row, identity in enumerate(canonical)}
    order = [row_by_id[identity] for identity in identities]
    if main["memberships_sha256"] != file_sha256(memberships):
        raise ValueError("Main and control annotation memberships differ")
    blocks = {"modern_annotations": _annotation_rows(memberships, canonical, order)}
    for name in CONTROL_PRIOR_PENALTIES:
        blocks[name] = _prior_rows(priors[name], name, canonical, identities)
    response = torch.load(geometry, map_location=device, weights_only=True)
    if tuple(response["perturbations"]) != partitions.fit:
        raise ValueError("Control response geometry FIT order differs")
    target = response["state"]["control_target"]
    if target.shape != (len(partitions.fit), 64):
        raise ValueError("Control response target requires 64 coordinates per FIT gene")
    family, _, receipt = fit_grouped(
        blocks,
        torch.arange(len(partitions.fit), device=device),
        target,
        {"modern_annotations": 1.0, **CONTROL_PRIOR_PENALTIES},
    )
    family = (family * 1.4).cpu().numpy()
    arrays = {}
    offset = 0
    for split, names, key in (
        ("fit", partitions.fit, "family64_fit"),
        ("tune", partitions.tune, "family64_tune"),
        ("hold", partitions.hold, "family64_hold_proxy"),
    ):
        arrays["perts_" + split] = np.asarray(names)
        arrays[key] = family[offset : offset + len(names)]
        offset += len(names)
    return arrays, {
        **receipt,
        "scale": 1.4,
        "source_hashes": {name: file_sha256(path) for name, path in priors.items()},
        "memberships_sha256": file_sha256(memberships),
        "geometry_sha256": file_sha256(geometry),
        "main_family_sha256": file_sha256(main_family),
    }
