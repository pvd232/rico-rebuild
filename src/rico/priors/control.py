"""Fit the control predictor's separate biological coordinates on FIT responses."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256, load_tensor_file
from rico.files import FileSource, open_binary
from rico.identifiers import load_gene_catalog
from rico.priors.gene_annotations import validate_memberships
from rico.priors.supervised_family import fit_grouped

CONTROL_PRIOR_PENALTIES = {
    "gene_annotations": 1.0,
    "ppi_spectral": 0.125,
    "corum": 1.0,
}


def _prior_rows(
    path: FileSource, name: str, canonical: list[str], identities: list[str]
) -> np.ndarray:
    """Join a canonical prior to perturbation rows without relying on file order."""
    with open_binary(path) as stream, np.load(stream, allow_pickle=False) as archive:
        ids = archive["hgnc_ids"].astype(str).tolist()
        values = archive["matrix" if name == "gene_annotations" else "E"]
        if len(ids) != len(set(ids)) or set(ids) != set(canonical):
            raise ValueError(f"Control {name} identities differ from the catalog")
        lookup = {identity: row for row, identity in enumerate(ids)}
        if values.ndim != 2 or len(values) != len(ids) or not np.isfinite(values).all():
            raise ValueError(f"Control {name} matrix axis differs")
        if name == "gene_annotations":
            validate_memberships(
                len(ids), tuple(archive["columns"].astype(str).tolist()), values
            )
        return values[[lookup[identity] for identity in identities]]


def fit_control_family(
    *,
    catalog_path: FileSource,
    main_family: FileSource,
    geometry: FileSource,
    partitions: PerturbationSplitOrder,
    priors: Mapping[str, FileSource],
    device: str,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Fit annotation, PPI and CORUM blocks against the shared all-treated FIT response target."""
    if set(priors) != set(CONTROL_PRIOR_PENALTIES):
        raise ValueError(
            "Control Family requires only annotation, PPI and CORUM priors"
        )
    catalog = load_gene_catalog(catalog_path)
    canonical = [gene.hgnc_id for gene in catalog.genes]
    main = load_tensor_file(main_family, device="cpu")
    if main["catalog_file_sha256"] != file_sha256(catalog_path):
        raise ValueError("Main and control catalogs differ")
    if main["memberships_sha256"] != file_sha256(priors["gene_annotations"]):
        raise ValueError("Main and control gene annotations differ")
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
    blocks = {
        name: _prior_rows(priors[name], name, canonical, identities)
        for name in CONTROL_PRIOR_PENALTIES
    }
    response = load_tensor_file(geometry, device=device)
    if tuple(response["perturbations"]) != partitions.fit:
        raise ValueError("Control response geometry FIT order differs")
    target = response["state"]["family_target"]
    # Widening the query representation keeps the separate control
    # regression on the original leading 64 FIT coordinates.
    if (
        target.ndim != 2
        or target.shape[0] != len(partitions.fit)
        or target.shape[1] not in (64, 128)
    ):
        raise ValueError("Control response target requires 64 coordinates per FIT gene")
    family, _, receipt = fit_grouped(
        blocks,
        torch.arange(len(partitions.fit), device=device),
        target[:, :64],
        CONTROL_PRIOR_PENALTIES,
    )
    family = (family * 1.4).cpu().numpy()
    arrays = {}
    offset = 0
    for split, names, key in (
        ("fit", partitions.fit, "family_fit"),
        ("tune", partitions.tune, "family_tune"),
        ("hold", partitions.hold, "family_hold_proxy"),
    ):
        arrays["perts_" + split] = np.asarray(names)
        arrays[key] = family[offset : offset + len(names)]
        offset += len(names)
    return arrays, {
        **receipt,
        "scale": 1.4,
        "target": "family_target",
        "response_population": response["state"].get("control_subtraction", "matched"),
        "source_hashes": {name: file_sha256(path) for name, path in priors.items()},
        "geometry_sha256": file_sha256(geometry),
        "main_family_sha256": file_sha256(main_family),
    }
