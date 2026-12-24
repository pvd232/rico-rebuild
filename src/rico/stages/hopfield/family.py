"""Apply a declared split to canonical Family coordinates."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import Field
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.identifiers import load_gene_catalog
from rico.priors.family_alignment import (
    FamilyCoordinates,
    align_family,
    align_transferred_family,
)


class FamilySelectionConfig(BuildConfig):
    scale: float = Field(default=1.0, gt=0, allow_inf_nan=False)


@build(config=FamilySelectionConfig)
def select_family(context: StageContext[FamilySelectionConfig]) -> None:
    family = load_tensor_file(context.input_file("family"), device="cpu")
    split = json.loads(context.input_file("split").read_text())
    if file_sha256(context.input_file("catalog")) != family["catalog_file_sha256"]:
        raise ValueError("Family catalog changed")
    values, identities = align_family(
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


class TransferQueryConfig(BuildConfig):
    """Bind the frozen representation and target normalization condition."""

    source_cell_line: Literal["k562", "rpe1"]
    target_cell_line: Literal["k562", "rpe1"]
    representation: Literal["family64", "graph_off", "graph_on"]
    scale_floor: float = Field(default=1e-6, gt=0, allow_inf_nan=False)


@build(config=TransferQueryConfig)
def select_transfer_family(context: StageContext[TransferQueryConfig]) -> None:
    """Transfer frozen source queries, never source response targets or decoders."""
    source = load_tensor_file(context.input_file("family"), device="cpu")
    split = json.loads(context.input_file("split").read_text())
    if split["supervised_partition"] != "fit":
        raise ValueError("Transfer normalization requires target FIT")
    if source["catalog_file_sha256"] != file_sha256(context.input_file("catalog")):
        raise ValueError("Source query catalog changed")
    if (
        source.get("source_cell_line") != context.config.source_cell_line
        or source.get("representation") != context.config.representation
    ):
        raise ValueError(
            "Frozen source identity or representation differs from declaration"
        )
    if context.config.source_cell_line == context.config.target_cell_line:
        raise ValueError("Use native Family selection for the same cell line")
    values, identities, mean, scale = align_transferred_family(
        FamilyCoordinates(
            family=source["family"],
            hgnc_ids=source["hgnc_ids"],
            fit_hgnc_ids=source["fit_hgnc_ids"],
        ),
        split["partitions"],
        load_gene_catalog(context.input_file("catalog")),
        scale_floor=context.config.scale_floor,
    )
    source_fit = set(source["fit_hgnc_ids"])
    save_tensor_file(
        context.outputs["family"],
        {
            "values": values,
            "hgnc_ids": identities,
            "symbols": split["partitions"],
            "supervised_partition": "fit",
            "source_cell_line": context.config.source_cell_line,
            "target_cell_line": context.config.target_cell_line,
            "representation": context.config.representation,
            "source_fit_hgnc_ids": source["fit_hgnc_ids"],
            "source_fit_exposed": {
                s: [h in source_fit for h in rows] for s, rows in identities.items()
            },
            "target_fit_mean": mean,
            "target_fit_scale": scale,
            "source_artifact_sha256": file_sha256(context.input_file("family")),
        },
    )
