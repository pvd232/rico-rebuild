"""Fit the shared model Family64 from biological annotations and FIT responses."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256, save_tensor_file
from rico.identifiers import load_gene_catalog
from rico.priors.modern_annotations import ModernGeneAnnotations
from rico.priors.supervised_family import fit_grouped


def fit_annotation_coordinates(
    *,
    memberships: Path,
    annotation_metadata: Path,
    catalog_path: Path,
    geometry: Path,
    partitions: PerturbationSplitOrder,
    device: str,
) -> dict[str, object]:
    """Use the 6,757 HGNC/UniProt columns to predict one shared 64-column frame."""
    catalog = load_gene_catalog(catalog_path)
    metadata = json.loads(annotation_metadata.read_bytes())
    if metadata["source_hashes"]["catalog"] != file_sha256(catalog_path):
        raise ValueError("Annotation metadata belongs to another gene catalog")
    with np.load(memberships, allow_pickle=False) as archive:
        identifiers = archive["hgnc_ids"].astype(str).tolist()
        columns = tuple(archive["columns"].astype(str).tolist())
        matrix = archive["matrix"].copy()
    if identifiers != [gene.hgnc_id for gene in catalog.genes]:
        raise ValueError("Annotation row identities differ from the gene catalog")
    if len(columns) != 6757 or len(set(columns)) != len(columns):
        raise ValueError("Main Family64 requires 6,757 unique annotation columns")
    if any(not term.startswith(("HGNC_GROUP:", "GO:", "KW:")) for term in columns):
        raise ValueError("Main Family64 accepts only HGNC and UniProt annotations")
    if (
        matrix.shape != (len(identifiers), len(columns))
        or not np.isin(matrix, (0, 1)).all()
    ):
        raise ValueError("Annotation matrix dimensions differ from its identities")
    annotations = ModernGeneAnnotations(
        catalog, columns, matrix, metadata["source_hashes"]
    )
    payload = torch.load(geometry, map_location=device, weights_only=True)
    if tuple(payload["perturbations"]) != partitions.fit:
        raise ValueError("Response geometry FIT order differs from the partition")
    target = payload["state"]["family_target"]
    if target.shape != (len(partitions.fit), 64):
        raise ValueError("Response geometry requires 64 coordinates per FIT gene")
    labels = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    symbols = partitions.fit + partitions.tune + partitions.hold
    canonical = [labels[name.casefold()] for name in symbols]
    design = annotations.rows_for(canonical)
    rows = torch.arange(len(partitions.fit), device=device)
    family, parts, receipt = fit_grouped(
        {"modern_annotations": design}, rows, target, {"modern_annotations": 1.0}
    )
    return {
        "family": family,
        "student_family": family.clone(),
        "proxy_family": family.clone(),
        "parts": parts,
        "hgnc_ids": canonical,
        "fit_hgnc_ids": canonical[: len(partitions.fit)],
        "catalog_file_sha256": file_sha256(catalog_path),
        "memberships_sha256": file_sha256(memberships),
        "geometry_sha256": file_sha256(geometry),
        "annotation_source_hashes": annotations.source_hashes,
        "receipt": receipt,
    }


@build(config=BuildConfig)
def annotation_family(context: StageContext[BuildConfig]) -> None:
    """Persist common teacher, student, proxy and Hopfield coordinates."""
    family = fit_annotation_coordinates(
        memberships=context.inputs["memberships"],
        annotation_metadata=context.inputs["annotation_metadata"],
        catalog_path=context.inputs["catalog"],
        geometry=context.inputs["response_geometry"],
        partitions=PerturbationSplitOrder.model_validate_json(
            context.inputs["partitions"].read_bytes()
        ),
        device="cuda",
    )
    save_tensor_file(context.outputs["family"], family)
