"""Fit the shared model Family64 from biological annotations and FIT responses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import Field
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.files import BinaryInput, open_binary
from rico.identifiers import load_gene_catalog
from rico.priors.gene_annotations import ANNOTATION_WIDTH, GeneAnnotations
from rico.priors.supervised_family import BASE_RIDGE, fit_grouped


def fit_annotation_coordinates(
    *,
    memberships: Path | BinaryInput,
    annotation_metadata: Path | BinaryInput,
    catalog_path: Path | BinaryInput,
    geometry: Path | BinaryInput,
    partitions: PerturbationSplitOrder,
    device: str,
    penalty: float = BASE_RIDGE,
) -> dict[str, object]:
    """Predict FIT response coordinates from 6,766 binary annotations.

    The catalog orders the membership matrix. The response target follows
    FIT order, so align all rows to FIT, TUNE, HOLD before choosing FIT rows.
    Only FIT rows determine means, scales and ridge coefficients.

    The returned family tensor has one row per perturbation. hgnc_ids
    identifies those rows and fit_hgnc_ids records the training subset.
    The receipt identifies the fitted weights by their SHA-256 digest.
    """
    catalog = load_gene_catalog(catalog_path)
    metadata = json.loads(annotation_metadata.read_bytes())
    if metadata["source_hashes"]["catalog"] != file_sha256(catalog_path):
        raise ValueError("Annotation metadata belongs to another gene catalog")
    # Two matrices can have identical axes and different membership values.
    # Only the matrix recorded alongside the source digests can inherit them.
    membership_digest = file_sha256(memberships)
    if metadata.get("memberships_sha256") != membership_digest:
        raise ValueError("Annotation metadata does not describe this membership matrix")
    with (
        open_binary(memberships) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        identifiers = archive["hgnc_ids"].astype(str).tolist()
        columns = tuple(archive["columns"].astype(str).tolist())
        matrix = archive["matrix"].copy()
    if identifiers != [gene.hgnc_id for gene in catalog.genes]:
        raise ValueError("Annotation row identities differ from the gene catalog")
    if len(columns) != ANNOTATION_WIDTH or len(set(columns)) != len(columns):
        raise ValueError("Main Family64 requires 6,766 unique annotation columns")
    if any(not term.startswith(("HGNC_GROUP:", "GO:", "KW:")) for term in columns):
        raise ValueError("Main Family64 accepts only HGNC and UniProt annotations")
    if (
        matrix.shape != (len(identifiers), len(columns))
        or not np.isin(matrix, (0, 1)).all()
    ):
        raise ValueError("Annotation matrix dimensions differ from its identities")
    annotations = GeneAnnotations(catalog, columns, matrix, metadata["source_hashes"])
    payload = load_tensor_file(geometry, device=device)
    if tuple(payload["perturbations"]) != partitions.fit:
        raise ValueError("Response geometry FIT order differs from the partition")
    target = payload["state"]["family_target"]
    if (
        target.ndim != 2
        or target.shape[0] != len(partitions.fit)
        or target.shape[1] not in (64, 128)
    ):
        raise ValueError(
            "Response geometry requires 64 or 128 coordinates per FIT gene"
        )
    labels = {
        label.casefold(): gene.hgnc_id
        for gene in catalog.genes
        for label in (gene.symbol, *gene.aliases)
    }
    symbols = partitions.fit + partitions.tune + partitions.hold
    canonical = [labels[name.casefold()] for name in symbols]
    if set(canonical) != set(identifiers):
        raise ValueError("Perturbation splits must cover the catalog")
    design = annotations.rows_for(canonical)
    rows = torch.arange(len(partitions.fit), device=device)
    family, parts, receipt = fit_grouped(
        {"gene_annotations": design},
        rows,
        target,
        {"gene_annotations": 1.0},
        base_ridge=penalty,
    )
    return {
        "family": family,
        "student_family": family.clone(),
        "proxy_family": family.clone(),
        "parts": parts,
        "hgnc_ids": canonical,
        "fit_hgnc_ids": canonical[: len(partitions.fit)],
        "catalog_file_sha256": file_sha256(catalog_path),
        "memberships_sha256": membership_digest,
        "geometry_sha256": file_sha256(geometry),
        "annotation_source_hashes": annotations.source_hashes,
        "receipt": receipt,
    }


class FamilyFitConfig(BuildConfig):
    """Run the same double-precision ridge solve on a CPU or the replay GPU."""

    device: Literal["cpu", "cuda"] = "cuda"
    penalty: float = Field(
        default=BASE_RIDGE,
        gt=0,
        allow_inf_nan=False,
        description="Absolute L2 penalty on the FIT annotation coefficients.",
    )


@build(config=FamilyFitConfig)
def annotation_family(context: StageContext[FamilyFitConfig]) -> None:
    """Save the predicted response coordinates for each perturbed gene.

    Hopfield uses them to compare a query gene with FIT genes. MIL combines
    them with protein interaction features and uses them to select similar
    FIT genes when building its regulatory neighborhoods.
    """
    family = fit_annotation_coordinates(
        memberships=context.input_file("memberships"),
        annotation_metadata=context.input_file("annotation_metadata"),
        catalog_path=context.input_file("catalog"),
        geometry=context.input_file("response_geometry"),
        partitions=PerturbationSplitOrder.model_validate_json(
            context.input_file("partitions").read_bytes()
        ),
        device=context.config.device,
        penalty=context.config.penalty,
    )
    save_tensor_file(context.outputs["family"], family)
