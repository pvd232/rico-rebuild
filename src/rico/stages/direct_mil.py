"""Expose Direct MIL reconstruction as Viper stages."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field
from viper.config import BuildConfig, EvalConfig, MetricConfig, TrainConfig
from viper.metrics import MetricContext, metric
from viper.randomness import capture_main_process_rng
from viper.resume import (
    DataLoaderConfiguration,
    DataLoaderResumeState,
    ResumeState,
    save_resume_state,
)
from viper.stages import StageContext, build, eval, train

from rico.domain.direct_mil import (
    COEFFICIENT_CORR_WEIGHT,
    DONOR_SUPPORT,
    DONOR_TEMPERATURE,
    EPOCHS,
    IDENTITY_MSE_WEIGHT,
    INFERENCE_FAMILY_WEIGHT,
    LEGACY_STEP02_HOLD_PEARSON_DELTA,
    checkpoint_payload,
    infer_direct_mil,
    load_checkpoint,
    load_prepared_arrays,
    NATIVE_FAMILY_SOURCES,
    prepare_native_direct_mil_arrays,
    save_prepared_arrays,
    train_direct_mil_student,
)
from rico.eval.metrics import pearson_delta
from rico.files import write_bytes_atomic, write_npz_compressed_atomic
from rico.hashing import sha256_file


class DirectMILPrepareConfig(BuildConfig):
    """Configure live-stack source preparation."""


class DirectMILTrainingConfig(TrainConfig):
    """Configure the live-stack student retrieval objective."""

    device: Literal["cpu", "cuda"] = "cuda"
    training_family_weight: float = Field(ge=0.0, le=12.0)


class DirectMILInferenceConfig(BuildConfig):
    """Configure checkpoint-only Direct MIL inference."""

    device: Literal["cpu", "cuda"] = "cuda"


class DirectMILEvaluationConfig(EvalConfig):
    """Configure Direct MIL PearsonDelta evaluation."""


@metric(metric_id="direct_mil_tune_coefficient_correlation", mode="stateless")
def direct_mil_tune_coefficient_correlation(
    _context: MetricContext[MetricConfig], value: float
) -> float:
    """Record TUNE coefficient row correlation for checkpoint selection."""
    return float(value)


@metric(metric_id="direct_mil_hold_pearson_delta", mode="stateless")
def direct_mil_hold_pearson_delta(
    context: MetricContext[MetricConfig],
) -> float:
    """Read HOLD PearsonDelta from the Direct MIL evaluation report."""
    report = json.loads(
        context.artifacts["evaluation_report"].read_text(encoding="utf-8")
    )
    return float(report["hold_PearsonDelta"])


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write one deterministic JSON file."""
    write_bytes_atomic(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
    )


@build(config=DirectMILPrepareConfig)
def prepare_direct_mil(context: StageContext[DirectMILPrepareConfig]) -> None:
    """Prepare the current Family64/coefficient geometry without HOLD truth."""
    arrays = prepare_native_direct_mil_arrays(
        gene_catalog_path=context.inputs["gene_catalog"],
        split_identity_path=context.inputs["split_identity"],
        coefficient_targets_path=context.inputs["coefficient_targets"],
        hold_gene_shift_path=context.inputs["hold_gene_shift"],
        prior_paths={
            name: context.inputs[name]
            for name in NATIVE_FAMILY_SOURCES
        },
    )
    save_prepared_arrays(context.outputs["prepared_arrays"], arrays)
    _write_json(
        context.outputs["preparation_record"],
        {
            "schema_version": 1,
            "student_input_shape": list(arrays.student_feature["fit"].shape),
            "student_input_components": {
                "family64": int(arrays.student_feature["fit"].shape[1]),
            },
            "teacher_fit_shape": list(arrays.teacher_fit.shape),
            "teacher_identity_source": "current_fit_coefficients_centered_svd128",
            "family64_shape": list(arrays.family_score["fit"].shape),
            "coefficient_fit_shape": list(arrays.coefficient_fit.shape),
            "coefficient_memory_shape": list(arrays.coefficient_memory.shape),
            "hold_response_truth_access": False,
            "retrieval": {
                "temperature": DONOR_TEMPERATURE,
                "inference_family_weight": INFERENCE_FAMILY_WEIGHT,
                "donor_support": DONOR_SUPPORT,
            },
        },
    )


@train(config=DirectMILTrainingConfig)
def train_direct_mil(context: StageContext[DirectMILTrainingConfig]) -> None:
    """Train one student using the configured Family64 logit weight."""
    started = time.perf_counter()
    device = torch.device(context.config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Direct MIL CUDA training requested without CUDA")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    arrays = load_prepared_arrays(context.inputs["prepared_arrays"])
    result = train_direct_mil_student(
        arrays,
        training_family_weight=float(context.config.training_family_weight),
        device=device,
        record_score=context.metrics[
            "direct_mil_tune_coefficient_correlation"
        ].record,
    )
    context.outputs["model"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        checkpoint_payload(
            result.model,
            training_family_weight=float(context.config.training_family_weight),
            best_epoch=result.best_epoch,
        ),
        context.outputs["model"],
    )
    save_resume_state(
        context.outputs["resume_state"],
        ResumeState(
            optimizer_state=result.optimizer_state,
            main_process_rng=capture_main_process_rng(
                context.numpy_generators,
                capture_legacy_global=True,
            ),
            dataloader=DataLoaderResumeState(
                configuration=DataLoaderConfiguration(workers=0),
                state_dict={"epoch": EPOCHS},
            ),
        ),
    )
    _write_json(
        context.outputs["training_record"],
        {
            "schema_version": 1,
            "training_family_weight": float(context.config.training_family_weight),
            "inference_family_weight": INFERENCE_FAMILY_WEIGHT,
            "same_training_and_inference_retrieval": (
                float(context.config.training_family_weight)
                == INFERENCE_FAMILY_WEIGHT
            ),
            "best_epoch": result.best_epoch,
            "best_tune_coeff_rowcorr": result.best_score,
            "history": result.history,
            "loss": {
                "coefficient_mse_weight": 1.0,
                "coefficient_corr_weight": COEFFICIENT_CORR_WEIGHT,
                "identity_mse_weight": IDENTITY_MSE_WEIGHT,
            },
            "hold_response_truth_access": False,
            "runtime_seconds": time.perf_counter() - started,
            "peak_gpu_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else 0
            ),
            "model_sha256": sha256_file(context.outputs["model"]),
        },
    )


@build(config=DirectMILInferenceConfig)
def infer_direct_mil_stage(
    context: StageContext[DirectMILInferenceConfig],
) -> None:
    """Run every split through the live Direct MIL inference scorer."""
    device = torch.device(context.config.device)
    arrays = load_prepared_arrays(context.inputs["prepared_arrays"])
    checkpoint, model = load_checkpoint(context.inputs["model"], device)
    predictions = infer_direct_mil(model, arrays, device=device)
    write_npz_compressed_atomic(
        context.outputs["predictions"],
        {
            **predictions,
            "perts_fit": arrays.perturbations["fit"],
            "perts_tune": arrays.perturbations["tune"],
            "perts_hold": arrays.perturbations["hold"],
        },
    )
    _write_json(
        context.outputs["inference_record"],
        {
            "schema_version": 1,
            "training_family_weight": float(checkpoint["training_family_weight"]),
            "inference_family_weight": INFERENCE_FAMILY_WEIGHT,
            "temperature": DONOR_TEMPERATURE,
            "donor_support": DONOR_SUPPORT,
            "hold_response_truth_access": False,
        },
    )


@eval(config=DirectMILEvaluationConfig)
def evaluate_direct_mil(
    context: StageContext[DirectMILEvaluationConfig],
) -> None:
    """Decode coefficients and score FIT, TUNE, and HOLD."""
    arrays = load_prepared_arrays(context.inputs["prepared_arrays"])
    with np.load(context.inputs["predictions"], allow_pickle=False) as archive:
        coefficient = {
            split: np.asarray(archive[f"coefficient_{split}"], dtype=np.float32)
            for split in ("fit", "tune", "hold")
        }
    with np.load(context.inputs["coefficient_targets"], allow_pickle=False) as archive:
        truth_fit = np.asarray(archive["matched_delta_fit"], dtype=np.float32)
        truth_tune = np.asarray(archive["matched_delta_tune"], dtype=np.float32)
        perts_fit = np.asarray(archive["perts_fit"]).astype(str)
        perts_tune = np.asarray(archive["perts_tune"]).astype(str)
    with np.load(
        context.inputs["global_control_scoring_truth"],
        allow_pickle=False,
    ) as archive:
        truth_hold = np.asarray(archive["global_delta_hold"], dtype=np.float32)
        perts_hold = np.asarray(archive["perts_hold"]).astype(str)

    if not np.array_equal(perts_fit, arrays.perturbations["fit"]):
        raise ValueError("FIT truth perturbation order differs")
    if not np.array_equal(perts_tune, arrays.perturbations["tune"]):
        raise ValueError("TUNE truth perturbation order differs")
    if not np.array_equal(perts_hold, arrays.perturbations["hold"]):
        raise ValueError("HOLD truth perturbation order differs")

    gene_fit = coefficient["fit"] @ arrays.decoder.T
    gene_tune = coefficient["tune"] @ arrays.decoder.T
    gene_hold = coefficient["hold"] @ arrays.decoder.T + arrays.hold_gene_shift
    scores = {
        "fit_PearsonDelta": pearson_delta(gene_fit, truth_fit),
        "tune_PearsonDelta": pearson_delta(gene_tune, truth_tune),
        "hold_PearsonDelta": pearson_delta(gene_hold, truth_hold),
    }
    _write_json(
        context.outputs["evaluation_report"],
        {
            "schema_version": 1,
            **scores,
            "legacy_step02_hold_PearsonDelta": LEGACY_STEP02_HOLD_PEARSON_DELTA,
            "hold_delta_vs_legacy": (
                scores["hold_PearsonDelta"] - LEGACY_STEP02_HOLD_PEARSON_DELTA
            ),
            "scoring_function": "src/rico/eval/metrics.py::pearson_delta",
            "fit_tune_surface": "ctrl19_matched_log1p_cp10k_gene_deltas",
            "hold_surface": "global_control_log1p_cp10k_gene_deltas",
        },
    )
    write_npz_compressed_atomic(
        context.outputs["predictions"],
        {
            "gene_fit": gene_fit.astype(np.float32),
            "gene_tune": gene_tune.astype(np.float32),
            "gene_hold": gene_hold.astype(np.float32),
            "perts_fit": arrays.perturbations["fit"],
            "perts_tune": arrays.perturbations["tune"],
            "perts_hold": arrays.perturbations["hold"],
        },
    )
