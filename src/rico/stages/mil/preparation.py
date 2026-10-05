"""Fitted annotation and canonical graph artifacts for the selected MIL model."""

from __future__ import annotations

import copy
import json

import numpy as np
import torch
from viper.config import BuildConfig, EmbedConfig
from viper.stages import StageContext, build, embed

from rico.domain.mil.inputs import (
    load_response_data,
    load_tensor_input,
    read_manifest,
)
from rico.domain.mil.serialization import (
    file_sha256,
    save_tensor_file,
    tensor_sha256,
)
from rico.identifiers import load_gene_catalog
from rico.priors.supervised_family import fit_grouped
from rico.stages.mil.components import apply_components


@build(config=BuildConfig)
def annotation_memberships(context: StageContext[BuildConfig]) -> None:
    """Join the complete frozen annotation vocabulary to model rows through HGNC IDs."""
    catalog = load_gene_catalog(context.inputs["catalog"])
    known = {g.hgnc_id for g in catalog.genes}
    manifest = read_manifest(context.inputs["manifest"])
    data = load_tensor_input(
        "response_data", context.inputs["response_data"], manifest, device="cpu"
    )["data"]
    with np.load(context.inputs["memberships"], allow_pickle=False) as source:
        ids = source["hgnc_ids"].astype(str).tolist()
        columns = source["columns"].astype(str).tolist()
        matrix = source["matrix"]
        if len(ids) != len(set(ids)) or not set(ids) <= known:
            raise ValueError(
                "Annotation identities are not unique canonical HGNC records"
            )
        if len(columns) != 6757 or len(set(columns)) != 6757:
            raise ValueError("Expected the frozen 6,757-column annotation vocabulary")
        if any(not c.startswith(("HGNC_GROUP:", "GO:", "KW:")) for c in columns):
            raise ValueError("Annotation vocabulary contains a nonbiological feature")
        if (
            matrix.shape != (len(ids), len(columns))
            or not np.isin(matrix, (0, 1)).all()
        ):
            raise ValueError("Expected complete binary annotation memberships")
        lookup = {h: i for i, h in enumerate(ids)}
        gene_ids = data["episodes"]["regulatory"]["hgnc_ids"]
        aligned: list[str | None] = [None] * len(data["identity"])
        for split, rows in data["split_rows"].items():
            for row, root in zip(
                rows.tolist(), data["episodes"]["roots"][split].tolist(), strict=True
            ):
                if aligned[row] is not None:
                    raise ValueError("Overlapping model identity rows")
                aligned[row] = gene_ids[root]
        if None in aligned or len(set(aligned)) != len(aligned):
            raise ValueError("Model identities are incomplete or repeated")
        values = matrix[[lookup[h] for h in aligned if h is not None]].astype(
            np.float32
        )
    save_tensor_file(
        context.outputs["annotations"],
        dict(
            matrix=torch.from_numpy(values),
            columns=columns,
            hgnc_ids=aligned,
            fit_rows=data["split_rows"]["fit"],
            catalog_sha256=file_sha256(context.inputs["catalog"]),
            memberships_sha256=file_sha256(context.inputs["memberships"]),
        ),
    )


@embed(config=EmbedConfig)
def fit_annotation_family(context: StageContext[EmbedConfig]) -> None:
    """Fit main Family64 on FIT response coordinates and preserve the complete control branch."""
    manifest = read_manifest(context.inputs["manifest"])
    state = load_tensor_input("dependency", context.inputs["dependency"], manifest)
    state = apply_components(state, context.inputs)
    annotations = torch.load(
        context.inputs["annotations"], map_location="cpu", weights_only=True
    )
    family, _, receipt = fit_grouped(
        {"modern_annotations": annotations["matrix"]},
        annotations["fit_rows"].cuda(),
        state["family_target"],
        {"modern_annotations": 1.0},
    )
    state.update(
        family=family, student_family=family.clone(), proxy_family=family.clone()
    )
    save_tensor_file(context.outputs["dependency"], state)
    updated = copy.deepcopy(manifest)
    updated["files"]["dependency"].update(
        sha256=file_sha256(context.outputs["dependency"]),
        bytes=context.outputs["dependency"].stat().st_size,
    )
    context.outputs["manifest"].write_text(json.dumps(updated, indent=2) + "\n")
    context.outputs["fit_record"].write_text(
        json.dumps(
            dict(
                receipt,
                annotations_sha256=file_sha256(context.inputs["annotations"]),
                family_sha256=tensor_sha256(family),
                control_branch="preserved",
                consumers=["teacher", "student", "canonical_proxies"],
            ),
            indent=2,
        )
        + "\n"
    )


@build(config=BuildConfig)
def canonical_proxy_geometry(context: StageContext[BuildConfig]) -> None:
    """Compute FIT-standardized Family64 cosine geometry for response-graph donor proxies."""
    from rico.domain.mil.inputs import proxy_geometry

    manifest = read_manifest(context.inputs["manifest"])
    data = load_response_data(context.inputs["response_data"], manifest)
    state = load_tensor_input("dependency", context.inputs["dependency"], manifest)
    state = apply_components(state, context.inputs)
    result = proxy_geometry(data.episodes, data.split_rows, state)
    save_tensor_file(context.outputs["geometry"], result)
