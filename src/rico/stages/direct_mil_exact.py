"""Viper stages for the faithful live Direct MIL replay."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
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

from rico.domain.direct_mil_exact import (
    BATCH_SIZE,
    EVAL_EVERY,
    STUDENT_EPOCHS,
    TEACHER_EPOCHS,
    DirectMILExactError,
    _read_family64,
    checkpoint_payload,
    infer_live_exact,
    load_exact_replay_inputs,
    load_student_checkpoint,
    rowwise_mean_correlation,
    train_live_student,
    train_live_teacher,
)
from rico.eval.metrics import pearson_delta
from rico.files import write_bytes_atomic, write_npz_compressed_atomic
from rico.hashing import sha256_file


class DirectMILExactTrainingConfig(TrainConfig):
    """Configure the faithful live teacher/student replay."""

    device: Literal["cpu", "cuda"] = "cuda"


class DirectMILExactInferenceConfig(BuildConfig):
    """Configure exact final scorer inference."""

    device: Literal["cpu", "cuda"] = "cuda"


class DirectMILExactEvaluationConfig(EvalConfig):
    """Configure current-surface PearsonDelta evaluation."""


@metric(metric_id="direct_mil_exact_tune_coefficient_correlation", mode="stateless")
def direct_mil_exact_tune_coefficient_correlation(
    _context: MetricContext[MetricConfig], value: float
) -> float:
    """Record the selected student's TUNE coefficient row correlation."""
    return float(value)


@metric(metric_id="direct_mil_exact_hold_pearson_delta", mode="stateless")
def direct_mil_exact_hold_pearson_delta(
    context: MetricContext[MetricConfig],
) -> float:
    """Read HOLD PearsonDelta from the exact replay evaluation report."""
    report = json.loads(
        context.artifacts["evaluation_report"].read_text(encoding="utf-8")
    )
    return float(report["hold_PearsonDelta"])


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    write_bytes_atomic(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
    )


def _parameter_diagnostics(model: torch.nn.Module) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, parameter in model.named_parameters():
        value = parameter.detach().cpu().float()
        output[name] = {
            "shape": list(value.shape),
            "norm": float(value.norm()),
            "mean": float(value.mean()),
            "std": float(value.std()) if value.numel() > 1 else 0.0,
            "minimum": float(value.min()),
            "maximum": float(value.max()),
        }
    return output


@train(config=DirectMILExactTrainingConfig)
def train_direct_mil_exact(
    context: StageContext[DirectMILExactTrainingConfig],
) -> None:
    """Train the live cell-bag teacher and one-slot prototype student."""
    started = time.perf_counter()
    device = torch.device(context.config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("exact Direct MIL CUDA training requested without CUDA")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    inputs = load_exact_replay_inputs(
        core83_path=context.inputs["core83"],
        response40_path=context.inputs["response40"],
        family64_path=context.inputs["family64"],
        coefficient_targets_path=context.inputs["coefficient_targets"],
        response_coordinates_path=context.inputs["response_coordinates"],
        control_state_path=context.inputs["control_state"],
    )
    teacher = train_live_teacher(inputs, device=device)
    student = train_live_student(inputs, teacher.teacher_z, device=device)
    measurement = context.metrics[
        "direct_mil_exact_tune_coefficient_correlation"
    ].record(student.best_score, epoch=student.best_epoch, step=student.best_epoch)

    context.outputs["model"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        checkpoint_payload(teacher, student),
        context.outputs["model"],
    )
    save_resume_state(
        context.outputs["resume_state"],
        ResumeState(
            optimizer_state=student.optimizer_state,
            main_process_rng=capture_main_process_rng(
                context.numpy_generators,
                capture_legacy_global=True,
            ),
            dataloader=DataLoaderResumeState(
                configuration=DataLoaderConfiguration(workers=0),
                state_dict={"epoch": STUDENT_EPOCHS},
            ),
        ),
    )

    memory_corr = rowwise_mean_correlation(
        student.coefficient_memory,
        inputs.coefficient["fit"],
    )
    memory_rmse = float(
        np.sqrt(
            np.mean(
                (
                    student.coefficient_memory
                    - inputs.coefficient["fit"]
                )
                ** 2
            )
        )
    )
    _write_json(
        context.outputs["training_record"],
        {
            "schema_version": 1,
            "historical_source_commit": "1fad83f6077c8d0db946f7fd769e9d69b7a99a29",
            "historical_active_path": {
                "teacher": "attention_mil_additive_core_response",
                "student": "one_slot_proto4_direct_coeff",
                "student_training_temperature": 0.06,
                "final_scoring_temperature": 0.10,
                "final_family_weight": 12.0,
                "student_loss": "pool_mse + coefficient_mse + 0.2*(1-rowcorr)",
            },
            "live_geometry": {
                "teacher_query_shape_fit": list(inputs.teacher_query["fit"].shape),
                "teacher_bag_shape_fit": list(inputs.bags["fit"].shape),
                "teacher_bag_shape_tune": list(inputs.bags["tune"].shape),
                "student_query_shape_fit": list(inputs.student_query["fit"].shape),
                "coefficient_shape_fit": list(inputs.coefficient["fit"].shape),
                "decoder_shape": list(inputs.decoder.shape),
                "teacher_epochs": TEACHER_EPOCHS,
                "student_epochs": STUDENT_EPOCHS,
                "eval_every": EVAL_EVERY,
                "batch_size": BATCH_SIZE,
            },
            "teacher": {
                "best_epoch": teacher.best_epoch,
                "best_tune_coeff_rowcorr": teacher.best_score,
                "history": teacher.history,
                "parameters": _parameter_diagnostics(teacher.model),
            },
            "student": {
                "best_epoch": student.best_epoch,
                "best_tune_coeff_rowcorr": float(measurement.value),
                "history": student.history,
                "parameters": _parameter_diagnostics(student.model),
            },
            "memory": {
                "fit_target_rowcorr": memory_corr,
                "fit_target_rmse": memory_rmse,
            },
            "runtime_seconds": time.perf_counter() - started,
            "peak_gpu_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else 0
            ),
            "model_sha256": sha256_file(context.outputs["model"]),
            "hold_response_truth_access": False,
        },
    )


@build(config=DirectMILExactInferenceConfig)
def infer_direct_mil_exact_stage(
    context: StageContext[DirectMILExactInferenceConfig],
) -> None:
    """Run exact Step02 scoring with current Family64 and live teacher identities."""
    device = torch.device(context.config.device)
    payload, model = load_student_checkpoint(context.inputs["model"], device)
    family, perturbations = _read_family64(context.inputs["family64"])

    # Exact inference only needs current Family64, selected student, teacher FIT
    # identities, and transformed coefficient memory. Build the minimal object
    # expected by infer_live_exact without touching response truth.
    class _InferenceInputs:
        pass

    inference_inputs = _InferenceInputs()
    inference_inputs.student_query = family
    inference_inputs.family = family

    predictions, diagnostics = infer_live_exact(
        model,
        inference_inputs,  # type: ignore[arg-type]
        np.asarray(payload["teacher_z_fit"].cpu(), dtype=np.float32),
        np.asarray(payload["coefficient_memory"].cpu(), dtype=np.float32),
        device=device,
    )
    write_npz_compressed_atomic(
        context.outputs["predictions"],
        {
            **predictions,
            "perts_fit": perturbations["fit"],
            "perts_tune": perturbations["tune"],
            "perts_hold": perturbations["hold"],
        },
    )
    _write_json(
        context.outputs["inference_record"],
        {
            "schema_version": 1,
            "student_best_epoch": int(payload["student_best_epoch"]),
            "teacher_best_epoch": int(payload["teacher_best_epoch"]),
            "temperature": 0.10,
            "family_weight": 12.0,
            "top_l": int(payload["teacher_z_fit"].shape[0]),
            "top_m": 1,
            "support": diagnostics,
            "hold_response_truth_access": False,
        },
    )


@eval(config=DirectMILExactEvaluationConfig)
def evaluate_direct_mil_exact(
    context: StageContext[DirectMILExactEvaluationConfig],
) -> None:
    """Decode live coefficients and score FIT/TUNE matched and HOLD global truth."""
    with np.load(context.inputs["predictions"], allow_pickle=False) as z:
        coefficient = {
            split: np.asarray(z[f"coefficient_{split}"], dtype=np.float32)
            for split in ("fit", "tune", "hold")
        }
        pred_perts = {
            split: np.asarray(z[f"perts_{split}"]).astype(str)
            for split in ("fit", "tune", "hold")
        }

    with np.load(context.inputs["coefficient_targets"], allow_pickle=False) as z:
        decoder = np.asarray(z["response_decoder"], dtype=np.float32)
        truth_fit = np.asarray(z["matched_delta_fit"], dtype=np.float32)
        truth_tune = np.asarray(z["matched_delta_tune"], dtype=np.float32)
        target_perts = {
            "fit": np.asarray(z["perts_fit"]).astype(str),
            "tune": np.asarray(z["perts_tune"]).astype(str),
            "hold": np.asarray(z["perts_hold"]).astype(str),
        }

    with np.load(context.inputs["hold_gene_shift"], allow_pickle=False) as z:
        hold_shift = np.asarray(z["gene_shift_hold"], dtype=np.float32)
        shift_perts = np.asarray(z["perts_hold"]).astype(str)

    with np.load(context.inputs["global_control_scoring_truth"], allow_pickle=False) as z:
        truth_hold = np.asarray(z["global_delta_hold"], dtype=np.float32)
        truth_hold_perts = np.asarray(z["perts_hold"]).astype(str)

    for split in ("fit", "tune", "hold"):
        if not np.array_equal(pred_perts[split], target_perts[split]):
            raise DirectMILExactError(f"prediction/target perturbation order differs: {split}")
    if not np.array_equal(pred_perts["hold"], shift_perts):
        raise DirectMILExactError("prediction/HOLD-shift perturbation order differs")
    if not np.array_equal(pred_perts["hold"], truth_hold_perts):
        raise DirectMILExactError("prediction/HOLD-truth perturbation order differs")

    gene_fit = coefficient["fit"] @ decoder.T
    gene_tune = coefficient["tune"] @ decoder.T
    gene_hold = coefficient["hold"] @ decoder.T + hold_shift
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
            "historical_v1953_step02_hold_PearsonDelta": 0.5924883417873266,
            "hold_delta_vs_historical_v1953_step02": (
                scores["hold_PearsonDelta"] - 0.5924883417873266
            ),
            "fit_tune_surface": "ctrl19_matched_log1p_cp10k_gene_deltas",
            "hold_surface": "global_control_log1p_cp10k_gene_deltas",
            "scoring_function": "src/rico/eval/metrics.py::pearson_delta",
        },
    )
    write_npz_compressed_atomic(
        context.outputs["gene_predictions"],
        {
            "gene_fit": gene_fit.astype(np.float32),
            "gene_tune": gene_tune.astype(np.float32),
            "gene_hold": gene_hold.astype(np.float32),
            "perts_fit": pred_perts["fit"],
            "perts_tune": pred_perts["tune"],
            "perts_hold": pred_perts["hold"],
        },
    )
