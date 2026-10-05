"""Apply a declared split to canonical Family64 coordinates."""

from __future__ import annotations

import json

import torch
from pydantic import Field
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.mil.serialization import file_sha256, save_tensor_file
from rico.identifiers import load_gene_catalog
from rico.priors.family64_alignment import align_family64


class FamilySelectionConfig(BuildConfig):
    scale: float = Field(default=1.0, gt=0, allow_inf_nan=False)


@build(config=FamilySelectionConfig)
def select_family64(context: StageContext[FamilySelectionConfig]) -> None:
    family = torch.load(context.inputs["family"], map_location="cpu", weights_only=True)
    split = json.loads(context.inputs["split"].read_text())
    if file_sha256(context.inputs["catalog"]) != family["catalog_file_sha256"]:
        raise ValueError("Family64 catalog changed")
    values, identities = align_family64(
        family,
        split["partitions"],
        load_gene_catalog(context.inputs["catalog"]),
        supervised_partition=split["supervised_partition"],
        scale=context.config.scale,
    )
    save_tensor_file(
        context.outputs["family"],
        {
            "values": values,
            "hgnc_ids": identities,
            "symbols": split["partitions"],
            "supervised_partition": split["supervised_partition"],
        },
    )
