"""Reconstruct model responses from the atlas and its control-program measurement."""

from __future__ import annotations

import numpy as np
from pydantic import Field
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.config import (
    ControlStateProjectionConfig,
    MatchedControlTransportConfig,
    ResponseGeometryConfig,
)
from rico.data.fast_h5ad import FastH5ADLoader
from rico.data.response_truth import build_hold_truth
from rico.domain.control_programs import write_deterministic_npz
from rico.domain.control_state import (
    PerturbationSplitOrder,
    build_control_state_projection,
    write_control_state_projection,
)
from rico.domain.gene_panels import ResponseProgramPanel
from rico.domain.mil.serialization import save_tensor_file
from rico.domain.response_geometry import build_response_geometry
from rico.domain.response_populations import build_response_populations
from rico.files import open_binary, write_bytes_atomic
from rico.serialization import model_json_bytes


class ResponseSplitConfig(BuildConfig):
    """Define the ordered perturbation partition used by both models."""

    partitions: PerturbationSplitOrder = Field(
        description="Disjoint FIT, TUNE and HOLD perturbations in model row order."
    )


class PopulationConfig(ResponseSplitConfig):
    """Restore missing cells with the QC projection. A null transport uses global controls."""

    projection: ControlStateProjectionConfig
    transport: MatchedControlTransportConfig | None


class GeometryConfig(ResponseSplitConfig):
    """Only FIT responses determine the directions stored for both models."""

    geometry: ResponseGeometryConfig


@build(config=BuildConfig)
def benchmark_truth(context: StageContext[BuildConfig]) -> None:
    """Publish HOLD truth separately from every learned model input."""
    partitions = PerturbationSplitOrder.model_validate_json(
        context.input_file("partitions").read_bytes()
    )
    values = build_hold_truth(
        raw_atlas=context.input_file("raw_atlas"),
        slim_atlas=context.input_file("slim_atlas"),
        control_state=context.input_file("control_state"),
        populations=context.input_file("population_responses"),
        partitions=partitions,
    )
    write_deterministic_npz(context.outputs["truth"], **values)
    write_deterministic_npz(
        context.outputs["split"],
        **{
            "perts": values["perts"],
            "rows": np.arange(len(partitions.hold), dtype=np.int64),
        },
    )


@build(config=PopulationConfig)
def response_populations(context: StageContext[PopulationConfig]) -> None:
    """Rebuild shared model responses from all original treated cells."""
    panel = ResponseProgramPanel.model_validate_json(
        context.input_file("response_program_panel").read_bytes()
    )
    result = build_response_populations(
        raw_atlas_path=context.input_file("raw_atlas"),
        slim_atlas_path=context.input_file("slim_atlas"),
        control_state_path=context.input_file("control_state"),
        control_state_metadata_path=context.input_file("control_state_metadata"),
        control_program_bank_path=context.input_file("control_program_bank"),
        control_program_bank_metadata_path=context.input_file(
            "control_program_bank_metadata"
        ),
        response_gene_ids=tuple(gene.ensembl_gene_id for gene in panel.genes),
        partitions=context.config.partitions,
        cell_residuals_destination=context.outputs["mil_cell_residuals"],
        projection=context.config.projection,
        transport=context.config.transport,
        device="cuda",
    )
    write_deterministic_npz(context.outputs["population_responses"], **result)


@build(config=GeometryConfig)
def response_geometry(context: StageContext[GeometryConfig]) -> None:
    """Persist the FIT response basis and teacher cell pool before downstream fitting."""
    result = build_response_geometry(
        context.input_file("population_responses"),
        context.input_file("mil_cell_residuals"),
        context.config.partitions,
        config=context.config.geometry,
        device="cuda",
    )
    save_tensor_file(
        context.outputs["response_geometry"],
        {
            "state": result.state,
            "gene_ids": result.gene_ids,
            "perturbations": result.perturbations,
        },
    )
    save_tensor_file(
        context.outputs["cell_pool"],
        {
            "values": result.cell_values,
            "offsets": result.cell_offsets,
            "farthest": result.farthest,
        },
    )


@build(config=ResponseSplitConfig)
def perturbation_splits(context: StageContext[ResponseSplitConfig]) -> None:
    """Bind the authored partition to perturbations present in the rebuilt atlas."""
    partitions = context.config.partitions
    with (
        open_binary(context.input_file("slim_atlas")) as stream,
        FastH5ADLoader(stream) as atlas,
    ):
        available = set(atlas.read_obs_column("gene").astype(str).tolist())
    required = set(partitions.fit + partitions.tune + partitions.hold)
    missing = required - available
    if missing:
        raise ValueError(
            f"Partition perturbations absent from atlas: {sorted(missing)}"
        )
    write_bytes_atomic(
        context.outputs["perturbation_splits"], model_json_bytes(partitions)
    )


@build(config=ControlStateProjectionConfig)
def control_state(context: StageContext[ControlStateProjectionConfig]) -> None:
    """Project control, FIT and TUNE cells onto the measured control-program bank."""
    result = build_control_state_projection(
        context.input_file("slim_atlas"),
        context.input_file("control_program_bank"),
        context.input_file("control_program_bank_metadata"),
        context.input_file("perturbation_splits"),
        context.config,
        device="cuda",
    )
    write_control_state_projection(
        context.outputs["control_state"],
        context.outputs["control_state_metadata"],
        result,
    )
