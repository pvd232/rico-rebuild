"""Viper stages for the strict 176-D one-student Direct MIL experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from viper.config import BuildConfig, EvalConfig
from viper.stages import StageContext, build, eval

from rico.domain.direct_mil import (
    DONOR_SUPPORT,
    DONOR_TEMPERATURE,
    INFERENCE_FAMILY_WEIGHT,
    save_prepared_arrays,
)
from rico.domain.direct_mil_strict import (
    _ridge_predict,
    prepare_strict_direct_mil_arrays,
)
from rico.eval.metrics import pearson_delta
from rico.files import write_bytes_atomic, write_npz_compressed_atomic


HISTORICAL_STEP02 = 0.5924883417873266
HISTORICAL_STEP03 = 0.6025499488874759
STEP03_ALPHAS = (100.0, 500.0, 1000.0, 1400.0, 2000.0, 5000.0)
STEP03_SHRINKS = (0.35, 0.50, 0.58, 0.70, 1.00)
SLOPE_RIDGE = 10.0
SLOPE_CLIP = (0.75, 1.35)


class StrictDirectMILPrepareConfig(BuildConfig):
    """Configure immutable strict builder behavior."""


class StrictDirectMILEvaluationConfig(EvalConfig):
    """Configure TUNE-selected, FIT-fit Step03 evaluation."""


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    write_bytes_atomic(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
    )


@build(config=StrictDirectMILPrepareConfig)
def prepare_strict_direct_mil(
    context: StageContext[StrictDirectMILPrepareConfig],
) -> None:
    """Build the legal 176-D query and FIT-only response/control geometry."""
    result = prepare_strict_direct_mil_arrays(
        family_axes_path=context.inputs["family_axes"],
        gene_family_path=context.inputs["gene_family"],
        protein_domains_path=context.inputs["protein_domains"],
        subcellular_path=context.inputs["subcellular"],
        corum_path=context.inputs["corum"],
        pathway_hallmark_path=context.inputs["pathway_hallmark"],
        ppi_spectral_path=context.inputs["ppi_spectral"],
        ppi_union_path=context.inputs["ppi_union"],
        ppr_src_path=context.inputs["ppr_src"],
        ppr_snk_path=context.inputs["ppr_snk"],
        ripple_path=context.inputs["ripple"],
        response_bundle_path=context.inputs["response_bundle"],
        ctrl19_path=context.inputs["ctrl19"],
    )
    arrays = result.arrays

    # Persist the existing DirectMILArrays contract plus strict-only evidence.
    write_npz_compressed_atomic(
        context.outputs["prepared_arrays"],
        {
            "student_feature_fit": arrays.student_feature["fit"],
            "student_feature_tune": arrays.student_feature["tune"],
            "student_feature_hold": arrays.student_feature["hold"],
            "family_score_fit": arrays.family_score["fit"],
            "family_score_tune": arrays.family_score["tune"],
            "family_score_hold": arrays.family_score["hold"],
            "teacher_z_fit": arrays.teacher_fit,
            "coefficient_fit": arrays.coefficient_fit,
            "coefficient_tune": arrays.coefficient_tune,
            "coefficient_memory": arrays.coefficient_memory,
            "decoder": arrays.decoder,
            "response_mean": result.response_mean,
            "hold_gene_shift": arrays.hold_gene_shift,
            "predicted_ctrl_tune": result.predicted_ctrl_tune,
            "predicted_ctrl_hold": result.predicted_ctrl_hold,
            "selected_shift_penalty": np.asarray(
                [result.selected_shift_penalty], dtype=np.float64
            ),
            "perts_fit": arrays.perturbations["fit"],
            "perts_tune": arrays.perturbations["tune"],
            "perts_hold": arrays.perturbations["hold"],
        },
    )
    _write_json(
        context.outputs["preparation_record"],
        {
            "schema_version": 1,
            "contract": "strict_176d_one_student_direct_mil",
            "student_input_shape_fit": list(arrays.student_feature["fit"].shape),
            "teacher_fit_shape": list(arrays.teacher_fit.shape),
            "coefficient_fit_shape": list(arrays.coefficient_fit.shape),
            "memory_shape": list(arrays.coefficient_memory.shape),
            "descriptor": result.descriptor_metadata,
            "control_shift": {
                "fit_scope": "FIT only",
                "selection_scope": "TUNE only",
                "refit_after_selection": False,
                "selected_penalty": result.selected_shift_penalty,
                "selected_tune_rowcorr": result.selected_shift_tune_rowcorr,
            },
            "retrieval": {
                "temperature": DONOR_TEMPERATURE,
                "family_weight": INFERENCE_FAMILY_WEIGHT,
                "fit_donor_count": DONOR_SUPPORT,
            },
            "pinned_family_axes_values_used": False,
            "hold_response_truth_access": False,
        },
    )


def _standardize_x(
    fit: np.ndarray,
    *others: np.ndarray,
) -> tuple[np.ndarray, ...]:
    mean = fit.mean(axis=0, keepdims=True)
    scale = fit.std(axis=0, keepdims=True)
    scale = np.where(scale > 1.0e-6, scale, 1.0)
    return tuple(
        np.nan_to_num((value - mean) / scale).astype(np.float64)
        for value in (fit, *others)
    )


def _ridge_fit(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
) -> np.ndarray:
    xa = np.concatenate(
        (x, np.ones((x.shape[0], 1), dtype=np.float64)), axis=1
    )
    reg = np.eye(xa.shape[1], dtype=np.float64) * float(alpha)
    reg[-1, -1] = 0.0
    return np.linalg.solve(xa.T @ xa + reg, xa.T @ y)


def _ridge_apply(x: np.ndarray, beta: np.ndarray) -> np.ndarray:
    xa = np.concatenate(
        (x, np.ones((x.shape[0], 1), dtype=np.float64)), axis=1
    )
    return np.asarray(xa @ beta, dtype=np.float32)


def _gene_slopes(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    numerator = np.sum(p * y, axis=0)
    denominator = np.sum(p * p, axis=0) + SLOPE_RIDGE
    slope = numerator / np.maximum(denominator, 1.0e-12)
    return np.clip(slope, SLOPE_CLIP[0], SLOPE_CLIP[1]).astype(np.float32)


@eval(config=StrictDirectMILEvaluationConfig)
def evaluate_strict_direct_mil(
    context: StageContext[StrictDirectMILEvaluationConfig],
) -> None:
    """Select Step03 only on TUNE, then open HOLD truth exactly for reporting."""
    with np.load(context.inputs["predictions"], allow_pickle=False) as z:
        coeff = {
            split: np.asarray(z[f"coefficient_{split}"], dtype=np.float32)
            for split in ("fit", "tune", "hold")
        }
        pred_perts = {
            split: np.asarray(z[f"perts_{split}"]).astype(str)
            for split in ("fit", "tune", "hold")
        }

    with np.load(context.inputs["prepared_arrays"], allow_pickle=False) as z:
        basis = np.asarray(z["decoder"], dtype=np.float32)
        response_mean = np.asarray(z["response_mean"], dtype=np.float32)
        hold_shift = np.asarray(z["hold_gene_shift"], dtype=np.float32)
        pred_ctrl_tune = np.asarray(z["predicted_ctrl_tune"], dtype=np.float32)
        pred_ctrl_hold = np.asarray(z["predicted_ctrl_hold"], dtype=np.float32)
        selected_shift_penalty = float(np.asarray(z["selected_shift_penalty"])[0])

    with np.load(context.inputs["response_bundle"], allow_pickle=False) as z:
        shift_fit = np.asarray(z["gene_shift_fit"], dtype=np.float32)
        shift_tune_truth = np.asarray(z["gene_shift_tune"], dtype=np.float32)
        response_perts = {
            split: np.asarray(z[f"perts_{split}"]).astype(str)
            for split in ("fit", "tune", "hold")
        }

    with np.load(context.inputs["ctrl19"], allow_pickle=False) as z:
        ctrl_fit = np.asarray(z["ctrl19_fit"], dtype=np.float32)
        ctrl_decoder = np.asarray(z["cluster_decoder"], dtype=np.float32)
        # Recompute to prove deployment-routed TUNE state; do not use ctrl19_tune.
        ctrl_tune_check = (
            np.asarray(z["cluster_probability_tune"], dtype=np.float32)
            @ ctrl_decoder
        ).astype(np.float32)
        ctrl_hold_check = (
            np.asarray(z["cluster_probability_hold"], dtype=np.float32)
            @ ctrl_decoder
        ).astype(np.float32)
    np.testing.assert_array_equal(pred_ctrl_tune, ctrl_tune_check)
    np.testing.assert_array_equal(pred_ctrl_hold, ctrl_hold_check)

    for split in ("fit", "tune", "hold"):
        if not np.array_equal(pred_perts[split], response_perts[split]):
            raise ValueError(f"prediction/response perturbation order differs: {split}")

    # Deployment-faithful predicted TUNE shift with FIT-only weights.
    tune_shift = _ridge_predict(
        ctrl_fit,
        shift_fit,
        pred_ctrl_tune,
        selected_shift_penalty,
    )

    matched = {
        split: np.asarray(coeff[split] @ basis.T + response_mean, dtype=np.float32)
        for split in ("fit", "tune", "hold")
    }
    base_fit = matched["fit"] + shift_fit
    base_tune = matched["tune"] + tune_shift
    base_hold = matched["hold"] + hold_shift

    # Open only FIT/TUNE truth for model/config selection.
    with np.load(
        context.inputs["global_control_scoring_truth"], allow_pickle=False
    ) as z:
        truth_fit = np.asarray(z["global_delta_fit"], dtype=np.float32)
        truth_tune = np.asarray(z["global_delta_tune"], dtype=np.float32)
        truth_perts_fit = np.asarray(z["perts_fit"]).astype(str)
        truth_perts_tune = np.asarray(z["perts_tune"]).astype(str)
    if not np.array_equal(truth_perts_fit, pred_perts["fit"]):
        raise ValueError("FIT global truth order differs")
    if not np.array_equal(truth_perts_tune, pred_perts["tune"]):
        raise ValueError("TUNE global truth order differs")

    step02_fit = float(pearson_delta(base_fit, truth_fit))
    step02_tune = float(pearson_delta(base_tune, truth_tune))

    x_fit_raw = np.concatenate((coeff["fit"], ctrl_fit), axis=1)
    x_tune_raw = np.concatenate((coeff["tune"], pred_ctrl_tune), axis=1)
    x_hold_raw = np.concatenate((coeff["hold"], pred_ctrl_hold), axis=1)
    x_fit, x_tune, x_hold = _standardize_x(
        x_fit_raw, x_tune_raw, x_hold_raw
    )

    selected: dict[str, Any] | None = None
    selected_beta: np.ndarray | None = None
    for alpha in STEP03_ALPHAS:
        beta = _ridge_fit(x_fit, truth_fit, alpha)
        ridge_fit = _ridge_apply(x_fit, beta)
        ridge_tune = _ridge_apply(x_tune, beta)
        for shrink in STEP03_SHRINKS:
            cand_fit = (
                (1.0 - shrink) * base_fit + shrink * ridge_fit
            ).astype(np.float32)
            cand_tune = (
                (1.0 - shrink) * base_tune + shrink * ridge_tune
            ).astype(np.float32)
            for slope_enabled in (False, True):
                if slope_enabled:
                    slopes = _gene_slopes(cand_fit, truth_fit)
                    tune_eval = cand_tune * slopes[None, :]
                else:
                    tune_eval = cand_tune
                tune_pd = float(pearson_delta(tune_eval, truth_tune))
                row = {
                    "alpha": float(alpha),
                    "shrink": float(shrink),
                    "slope_enabled": bool(slope_enabled),
                    "tune_PearsonDelta": tune_pd,
                }
                if selected is None or tune_pd > selected["tune_PearsonDelta"]:
                    selected = row
                    selected_beta = beta.copy()

    if selected is None or selected_beta is None:
        raise RuntimeError("strict Step03 selection produced no candidate")

    # Freeze selected FIT-only weights/config before HOLD truth is opened.
    shrink = float(selected["shrink"])
    ridge_fit = _ridge_apply(x_fit, selected_beta)
    ridge_tune = _ridge_apply(x_tune, selected_beta)
    ridge_hold = _ridge_apply(x_hold, selected_beta)
    final_fit = ((1.0 - shrink) * base_fit + shrink * ridge_fit).astype(np.float32)
    final_tune = ((1.0 - shrink) * base_tune + shrink * ridge_tune).astype(np.float32)
    final_hold = ((1.0 - shrink) * base_hold + shrink * ridge_hold).astype(np.float32)
    if selected["slope_enabled"]:
        slopes = _gene_slopes(final_fit, truth_fit)
        final_fit *= slopes[None, :]
        final_tune *= slopes[None, :]
        final_hold *= slopes[None, :]

    final_fit_pd = float(pearson_delta(final_fit, truth_fit))
    final_tune_pd = float(pearson_delta(final_tune, truth_tune))

    # First and only HOLD truth access in this stage.
    with np.load(
        context.inputs["global_control_scoring_truth"], allow_pickle=False
    ) as z:
        truth_hold = np.asarray(z["global_delta_hold"], dtype=np.float32)
        truth_perts_hold = np.asarray(z["perts_hold"]).astype(str)
    if not np.array_equal(truth_perts_hold, pred_perts["hold"]):
        raise ValueError("HOLD global truth order differs")

    step02_hold = float(pearson_delta(base_hold, truth_hold))
    final_hold_pd = float(pearson_delta(final_hold, truth_hold))

    _write_json(
        context.outputs["evaluation_report"],
        {
            "schema_version": 1,
            "contract": "strict_176d_one_student_direct_mil",
            "fit_scope": "FIT only",
            "selection_scope": "TUNE only",
            "tune_refit": False,
            "hold_selection": False,
            "step02_fit_PearsonDelta": step02_fit,
            "step02_tune_PearsonDelta": step02_tune,
            "step02_hold_PearsonDelta": step02_hold,
            "step03_fit_PearsonDelta": final_fit_pd,
            "step03_tune_PearsonDelta": final_tune_pd,
            "step03_hold_PearsonDelta": final_hold_pd,
            "hold_PearsonDelta": final_hold_pd,
            "selected_step03": selected,
            "selected_shift_penalty": selected_shift_penalty,
            "historical_step02_hold_PearsonDelta": HISTORICAL_STEP02,
            "historical_step03_hold_PearsonDelta": HISTORICAL_STEP03,
            "delta_step02_vs_historical": step02_hold - HISTORICAL_STEP02,
            "delta_step03_vs_historical": final_hold_pd - HISTORICAL_STEP03,
            "student_input_width": 176,
            "fit_donor_count": DONOR_SUPPORT,
            "retrieval_temperature": DONOR_TEMPERATURE,
            "family_weight": INFERENCE_FAMILY_WEIGHT,
        },
    )
    write_npz_compressed_atomic(
        context.outputs["predictions"],
        {
            "step02_gene_fit": base_fit,
            "step02_gene_tune": base_tune,
            "step02_gene_hold": base_hold,
            "step03_gene_fit": final_fit,
            "step03_gene_tune": final_tune,
            "step03_gene_hold": final_hold,
            "perts_fit": pred_perts["fit"],
            "perts_tune": pred_perts["tune"],
            "perts_hold": pred_perts["hold"],
        },
    )
