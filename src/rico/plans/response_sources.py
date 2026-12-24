"""Connect the original atlas and control-program bank to model response targets."""

from __future__ import annotations

from viper.authoring import StageDraft, StageInputDraft, stage
from viper.outputs import output
from viper.roles import DataRole

from rico.config import ResponseSettings
from rico.domain.control_state import PerturbationSplitOrder
from rico.stages.response_sources import (
    GeometryConfig,
    PopulationConfig,
    ResponseSplitConfig,
    benchmark_truth,
    control_state,
    perturbation_splits,
    response_geometry,
    response_populations,
)


def declare_benchmark_truth(
    *,
    raw_atlas: StageInputDraft,
    slim_atlas: StageInputDraft,
    control_state: StageInputDraft,
    population_responses: StageInputDraft,
    partitions: StageInputDraft,
) -> StageDraft:
    """Measure the global-control HOLD responses once for both models."""
    return stage(
        benchmark_truth,
        stage_id="build_benchmark_truth",
        inputs={
            "raw_atlas": raw_atlas,
            "slim_atlas": slim_atlas,
            "control_state": control_state,
            "population_responses": population_responses,
            "partitions": partitions,
        },
        outputs={
            "truth": output(
                relative_path="truth/hold.npz", data_role=DataRole.BENCHMARK
            ),
            "split": output(
                relative_path="truth/hold_split.npz", data_role=DataRole.BENCHMARK
            ),
        },
        input_roots="download",
        reuse="verified",
    )


def declare_response_population_pipeline(
    *,
    raw_atlas: StageInputDraft,
    slim_atlas: StageInputDraft,
    control_state: StageInputDraft,
    control_state_metadata: StageInputDraft,
    control_program_bank: StageInputDraft,
    control_program_bank_metadata: StageInputDraft,
    response_program_panel: StageInputDraft,
    partitions: PerturbationSplitOrder,
    settings: ResponseSettings = ResponseSettings(),
    recovered_axis: bool = False,
) -> dict[str, StageDraft]:
    """Reuse a sealed projection to fit populations and FIT-only geometry.

    The recovered reference axis has an explicit verified external metadata
    root; it must not be represented as a publisher download.
    """
    populations = stage(
        response_populations,
        stage_id="build_response_populations",
        config=PopulationConfig(
            partitions=partitions,
            transport=settings.transport if settings.subtraction == "matched" else None,
        ),
        inputs={
            "raw_atlas": raw_atlas,
            "slim_atlas": slim_atlas,
            "control_state": control_state,
            "control_state_metadata": control_state_metadata,
            "control_program_bank": control_program_bank,
            "control_program_bank_metadata": control_program_bank_metadata,
            "response_program_panel": response_program_panel,
        },
        outputs={
            "population_responses": output(
                relative_path="responses/population_responses.npz",
                data_role=DataRole.TUNE,
            ),
            "mil_cell_residuals": output(
                relative_path="responses/mil_cells.npy", data_role=DataRole.TUNE
            ),
        },
        input_roots="any" if recovered_axis else "download",
        reuse="verified",
    )
    geometry = stage(
        response_geometry,
        stage_id="fit_response_geometry",
        config=GeometryConfig(partitions=partitions, geometry=settings.geometry),
        inputs={
            "population_responses": populations.outputs["population_responses"],
            "mil_cell_residuals": populations.outputs["mil_cell_residuals"],
        },
        outputs={
            "response_geometry": output(
                relative_path="responses/response_geometry.pt", data_role=DataRole.TUNE
            ),
            "cell_pool": output(
                relative_path="responses/cell_pool.pt", data_role=DataRole.TUNE
            ),
        },
        input_roots="any" if recovered_axis else "download",
        reuse="verified",
    )
    return {
        "build_response_populations": populations,
        "fit_response_geometry": geometry,
    }


def declare_response_source_pipeline(
    *,
    raw_atlas: StageInputDraft,
    slim_atlas: StageInputDraft,
    control_program_bank: StageInputDraft,
    control_program_bank_metadata: StageInputDraft,
    response_program_panel: StageInputDraft,
    partitions: PerturbationSplitOrder,
    settings: ResponseSettings = ResponseSettings(),
) -> dict[str, StageDraft]:
    """Reconstruct the adopted FIT/TUNE responses from download-rooted measurements."""
    splits = stage(
        perturbation_splits,
        stage_id="build_perturbation_splits",
        config=ResponseSplitConfig(partitions=partitions),
        inputs={"slim_atlas": slim_atlas},
        outputs={
            "perturbation_splits": output(
                relative_path="splits/perturbations.json", data_role=DataRole.TRAIN
            )
        },
        input_roots="download",
        reuse="verified",
    )
    projection = stage(
        control_state,
        stage_id="build_control_state_projection",
        config=settings.projection,
        inputs={
            "slim_atlas": slim_atlas,
            "control_program_bank": control_program_bank,
            "control_program_bank_metadata": control_program_bank_metadata,
            "perturbation_splits": splits.outputs["perturbation_splits"],
        },
        outputs={
            "control_state": output(
                relative_path="control/control_state.npz", data_role=DataRole.TRAIN
            ),
            "control_state_metadata": output(
                relative_path="control/control_state.json", data_role=DataRole.TRAIN
            ),
        },
        input_roots="download",
        reuse="verified",
    )
    response = declare_response_population_pipeline(
        raw_atlas=raw_atlas,
        slim_atlas=slim_atlas,
        control_state=projection.outputs["control_state"],
        control_state_metadata=projection.outputs["control_state_metadata"],
        control_program_bank=control_program_bank,
        control_program_bank_metadata=control_program_bank_metadata,
        response_program_panel=response_program_panel,
        partitions=partitions,
        settings=settings,
    )
    populations = response["build_response_populations"]
    return {
        "build_perturbation_splits": splits,
        "build_control_state_projection": projection,
        **response,
        "build_benchmark_truth": declare_benchmark_truth(
            raw_atlas=raw_atlas,
            slim_atlas=slim_atlas,
            control_state=projection.outputs["control_state"],
            population_responses=populations.outputs["population_responses"],
            partitions=splits.outputs["perturbation_splits"],
        ),
    }
