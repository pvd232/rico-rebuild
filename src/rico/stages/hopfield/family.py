"""Apply a declared split to canonical Family64 coordinates."""

from __future__ import annotations

import json

from pydantic import Field
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.identifiers import load_gene_catalog
from rico.priors.family64_alignment import FamilyCoordinates, align_family64


class FamilySelectionConfig(BuildConfig):
    scale: float = Field(default=1.0, gt=0, allow_inf_nan=False)


@build(config=FamilySelectionConfig)
def select_family64(context: StageContext[FamilySelectionConfig]) -> None:
    family = load_tensor_file(context.input_file("family"), device="cpu")
    split = json.loads(context.input_file("split").read_text())
    if file_sha256(context.input_file("catalog")) != family["catalog_file_sha256"]:
        raise ValueError("Family64 catalog changed")
    values, identities = align_family64(
        FamilyCoordinates(
            family=family["family"],
            hgnc_ids=family["hgnc_ids"],
            fit_hgnc_ids=family["fit_hgnc_ids"],
        ),
        split["partitions"],
        load_gene_catalog(context.input_file("catalog")),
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
