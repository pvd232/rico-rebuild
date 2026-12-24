"""Recover a checked control transform from existing native artifacts."""

import numpy as np
from pydantic import Field
from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.config import ControlStateProjectionConfig
from rico.data.fast_h5ad import FastH5ADLoader
from rico.domain.control_adjustment import (
    ControlAdjustmentBinding,
    ControlCovariateTransform,
    apply_control_adjustment,
    recover_control_covariate_transform,
)
from rico.domain.control_programs import (
    _ieg_score,
    _load_control_residual_source,
    load_control_residuals,
)
from rico.domain.control_state import (
    _load_program_bank,
    build_control_state_projection,
    write_control_state_projection,
)
from rico.domain.gene_panels import ControlProgramPanel
from rico.domain.matched_control_residuals import _load_control_state
from rico.files import open_binary, write_bytes_atomic, write_json_atomic
from rico.hashing import ordered_strings_sha256
from rico.serialization import model_json_bytes
from rico.solvers.nnls import prepare_dense_nnls, solve_dense_nnls


@build(config=BuildConfig)
def recover_control_adjustment(context: StageContext[BuildConfig]) -> None:
    """Recover standardization statistics and verify the original control residuals."""
    panel = ControlProgramPanel.model_validate_json(
        context.input_file("panel").read_bytes()
    )
    residuals = load_control_residuals(
        context.input_file("residuals"), context.input_file("metadata"), panel
    )
    source = _load_control_residual_source(
        context.input_file("slim_atlas"), panel, panel.control_label
    )
    record = recover_control_covariate_transform(source, residuals)
    write_bytes_atomic(context.outputs["transform"], model_json_bytes(record))


@build(config=ControlStateProjectionConfig)
def project_adjusted_control_state(
    context: StageContext[ControlStateProjectionConfig],
) -> None:
    """Project with the recovered control-fitted transform; retain the original bank."""
    panel = ControlProgramPanel.model_validate_json(
        context.input_file("panel").read_bytes()
    )
    residuals = load_control_residuals(
        context.input_file("residuals"), context.input_file("metadata"), panel
    )
    transform = ControlCovariateTransform.model_validate_json(
        context.input_file("transform").read_bytes()
    )
    result = build_control_state_projection(
        context.input_file("slim_atlas"),
        context.input_file("control_program_bank"),
        context.input_file("control_program_bank_metadata"),
        context.input_file("perturbation_splits"),
        context.config,
        device="cuda",
        adjustment=ControlAdjustmentBinding(transform, residuals),
    )
    write_control_state_projection(
        context.outputs["control_state"],
        context.outputs["control_state_metadata"],
        result,
    )


class ControlAdjustmentPilotConfig(BuildConfig):
    """Define the paired sample for the projection-surface ablation."""

    cells_per_split: int = Field(default=256, gt=0)
    seed: int = 20261224
    projection: ControlStateProjectionConfig = ControlStateProjectionConfig(
        max_iterations=1500
    )


@build(config=ControlAdjustmentPilotConfig)
def compare_control_adjustment(
    context: StageContext[ControlAdjustmentPilotConfig],
) -> None:
    """Compare raw and consistent adjusted projections on identical native cells."""
    panel = ControlProgramPanel.model_validate_json(
        context.input_file("panel").read_bytes()
    )
    residuals = load_control_residuals(
        context.input_file("residuals"), context.input_file("metadata"), panel
    )
    transform = ControlCovariateTransform.model_validate_json(
        context.input_file("transform").read_bytes()
    )
    binding = ControlAdjustmentBinding(transform, residuals)
    bank = _load_program_bank(
        context.input_file("control_program_bank"),
        context.input_file("control_program_bank_metadata"),
    )
    state = _load_control_state(
        context.input_file("control_state"),
        context.input_file("control_state_metadata"),
    )
    if (
        bank.metadata.programs_sha256 != state.metadata.program_bank_sha256
        or transform.control_cell_ids_sha256 != bank.metadata.control_cell_ids_sha256
        or transform.control_gene_ids_sha256 != bank.metadata.control_gene_ids_sha256
        or tuple(state.gene_ids) != bank.gene_ids
        or state.metadata.adjustment_transform_sha256 is not None
    ):
        raise ValueError(
            "the baseline projection, control transform and bank must share their original identities"
        )
    rng = np.random.default_rng(context.config.seed)
    splits = ("control", "fit", "tune")
    selected = np.concatenate(
        [
            rng.choice(
                np.flatnonzero(state.split_labels == split),
                size=context.config.cells_per_split,
                replace=False,
            )
            for split in splits
        ]
    )
    ids = tuple(str(state.cell_ids[index]) for index in selected)
    with (
        open_binary(context.input_file("slim_atlas")) as stream,
        FastH5ADLoader(stream) as atlas,
    ):
        lookup = {str(name): index for index, name in enumerate(atlas.obs_names)}
        rows = np.asarray([lookup[name] for name in ids], dtype=np.int64)
        selected_expression = atlas.read_selected(row_idx=rows, gene_ids=bank.gene_ids)
        if selected_expression.missing_gene_ids:
            raise ValueError("pilot expression lacks bank genes")
        ieg, present, missing = _ieg_score(
            atlas, rows, residuals.metadata.immediate_early_genes_present
        )
        if missing or present != residuals.metadata.immediate_early_genes_present:
            raise ValueError("pilot IEG source differs from control fit")
        mito = atlas.read_obs_column("mitopercent")[rows].astype(np.float32)
        adjusted = apply_control_adjustment(
            selected_expression.values,
            mito,
            ieg,
            binding.transform.means,
            binding.transform.scales,
            residuals.regression_coefficients,
            residuals.gene_shifts,
        ).numpy()
    kernel = prepare_dense_nnls(bank.programs, device="cpu")
    projected = solve_dense_nnls(
        adjusted,
        kernel,
        max_iterations=context.config.projection.max_iterations,
        tolerance=context.config.projection.tolerance,
    )
    original = state.coefficients[selected]
    comparisons = {}
    for split in splits:
        mask = state.split_labels[selected] == split
        raw, corrected = original[mask], projected.coefficients[mask]
        raw_nonzero = np.linalg.norm(raw, axis=1)
        adjusted_nonzero = np.linalg.norm(corrected, axis=1)
        denom = raw_nonzero * adjusted_nonzero
        valid = denom > 0
        comparisons[split] = {
            "cell_count": int(mask.sum()),
            "mean_coefficient_l2_change": float(
                np.linalg.norm(corrected - raw, axis=1).mean()
            ),
            "median_coefficient_cosine": float(
                np.median(np.sum(raw[valid] * corrected[valid], axis=1) / denom[valid])
            )
            if valid.any()
            else None,
            "raw_zero_projection_cells": int(np.count_nonzero(raw_nonzero == 0)),
            "adjusted_zero_projection_cells": int(
                np.count_nonzero(adjusted_nonzero == 0)
            ),
            "negative_adjusted_expression_fraction": float(np.mean(adjusted[mask] < 0)),
        }
    write_json_atomic(
        context.outputs["results"],
        {
            "sample_cell_ids_sha256": ordered_strings_sha256(ids),
            "program_bank_sha256": bank.metadata.programs_sha256,
            "transform_sha256": binding.sha256,
            "adjusted_converged": projected.converged,
            "adjusted_maximum_kkt_violation": projected.maximum_kkt_violation,
            "compared_splits": comparisons,
        },
    )


@build(config=BuildConfig)
def compare_response_adjustment(context: StageContext[BuildConfig]) -> None:
    """Compare the two native response artifacts against one frozen scoring truth."""
    with (
        open_binary(context.input_file("baseline")) as baseline_stream,
        open_binary(context.input_file("adjusted")) as adjusted_stream,
        np.load(baseline_stream, allow_pickle=False) as baseline,
        np.load(adjusted_stream, allow_pickle=False) as adjusted,
    ):
        for axis in (
            "perturbation_labels",
            "response_gene_ids",
            "split_labels",
            "global_control_truth",
        ):
            if not np.array_equal(baseline[axis], adjusted[axis]):
                raise ValueError(f"Response ablation changed the frozen {axis}")
        splits = adjusted["split_labels"]
        if set(splits.tolist()) != {"fit", "tune"}:
            raise ValueError("Only FIT and TUNE response surfaces are permitted")
        before = baseline["residuals"].astype(np.float64)
        after = adjusted["residuals"].astype(np.float64)
        before_norm = np.linalg.norm(before, axis=1)
        after_norm = np.linalg.norm(after, axis=1)
        cosine = (before * after).sum(1) / np.maximum(before_norm * after_norm, 1e-30)
        change = np.linalg.norm(after - before, axis=1)
        report: dict[str, object] = {"identical_global_truth": True}
        for split in ("fit", "tune"):
            mask = splits == split
            report[split] = {
                "perturbations": int(mask.sum()),
                "median_response_cosine": float(np.median(cosine[mask])),
                "mean_response_l2_change": float(change[mask].mean()),
                "mean_baseline_response_norm": float(before_norm[mask].mean()),
                "mean_adjusted_response_norm": float(after_norm[mask].mean()),
            }
    write_json_atomic(context.outputs["results"], report)
