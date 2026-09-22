"""Expose the source-derived v1938 Hopfield lifecycle as VIPER stages."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from viper.config import MetricConfig
from viper.metrics import MetricContext, metric
from viper.randomness import capture_main_process_rng
from viper.resume import (
    DataLoaderConfiguration,
    DataLoaderResumeState,
    ResumeState,
    save_resume_state,
)
from viper.stages import StageContext, build, diagnostic, eval, train

from rico.domain.hopfield import (
    CANONICAL_SCORING_SURFACE,
    HISTORICAL_MODEL_SOURCES,
    HISTORICAL_SOURCE_COMMIT,
    PREDICTION_TEMPERATURE,
    PREDICTION_TOPK,
    SPLITS,
    HopfieldArrays,
    HopfieldConstructionConfig,
    HopfieldDiagnosticConfig,
    HopfieldEncoder,
    HopfieldEvaluationConfig,
    HopfieldInferenceConfig,
    HopfieldInputError,
    HopfieldTrainingConfig,
    checkpoint_payload,
    configure_reproducible_torch,
    initialized_parameter_digests,
    load_checkpoint,
    load_global_control_scoring_truth,
    load_hopfield_arrays,
    predict_raw_gene_readout,
    require_hopfield_training_capacity,
    resolve_device,
    rowwise_mean_correlation,
    train_v1938_encoder,
)
from rico.eval.metrics import (
    pearson_delta,
    resolve_pearson_delta_evaluator,
    score_pearson_delta,
)
from rico.files import write_bytes_atomic, write_npz_compressed_atomic
from rico.hashing import sha256_file, typed_array_sha256


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write deterministic JSON through the repository's atomic file boundary."""

    write_bytes_atomic(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
    )


def _arrays(context: StageContext[Any], family64_scale: float = 1.3) -> HopfieldArrays:
    """Load the explicit source artifacts shared by H7 model stages."""
    if "unrotated_descriptors" in context.inputs:
        from rico.domain.unrotated import load_unrotated_hopfield_arrays

        return load_unrotated_hopfield_arrays(
            unrotated_descriptors_path=context.inputs["unrotated_descriptors"],
            response_targets_path=context.inputs["response_targets"],
            response_targets_metadata_path=context.inputs["response_targets_metadata"],
        )
    return load_hopfield_arrays(
        core83_path=context.inputs["core83"],
        response40_path=context.inputs["response40"],
        family64_path=context.inputs["family64"],
        response_targets_path=context.inputs["response_targets"],
        response_targets_metadata_path=context.inputs["response_targets_metadata"],
        family64_scale=family64_scale,
    )


@metric(metric_id="tune_coefficient_correlation", mode="stateless")
def tune_coefficient_correlation(
    _context: MetricContext[MetricConfig], value: float
) -> float:
    """Record the tune coefficient correlation used to select a checkpoint."""

    return float(value)


@metric(metric_id="hold_pearson_delta", mode="stateless")
def hold_pearson_delta(context: MetricContext[MetricConfig]) -> float:
    """Read the canonical hold PearsonDelta from the evaluation report."""

    report = json.loads(
        context.artifacts["evaluation_report"].read_text(encoding="utf-8")
    )
    return float(report["candidate"]["pearson_delta"])


@build(config=HopfieldConstructionConfig)
def construct_hopfield(
    context: StageContext[HopfieldConstructionConfig],
) -> None:
    """Persist the initialized encoder, bound bundle identity, and fit memory."""

    arrays = _arrays(context, context.config.family64_scale)
    device = torch.device("cpu")
    configure_reproducible_torch(context.config.seed, device)
    model = HopfieldEncoder(
        arrays.feature_dim,
        context.config.hidden_dim,
        context.config.latent_dim,
        architecture=context.config.architecture,
        transformer_token_dim=context.config.transformer_token_dim,
        transformer_heads=context.config.transformer_heads,
        transformer_layers=context.config.transformer_layers,
        value_rank=context.config.value_rank,
        value_residual_scale=context.config.value_residual_scale,
    )
    context.outputs["initialized_encoder"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        checkpoint_payload(
            model,
            arrays=arrays,
            config=context.config,
            epoch=0,
        ),
        context.outputs["initialized_encoder"],
    )
    write_npz_compressed_atomic(
        context.outputs["memory_layout"],
        {
            "fit_features": arrays.feature["fit"],
            "tune_features": arrays.feature["tune"],
            "hold_features": arrays.feature["hold"],
            "fit_coefficients": arrays.coefficient["fit"],
            "tune_coefficients": arrays.coefficient["tune"],
            "fit_matched_delta": arrays.matched_delta["fit"],
            "perts_fit": arrays.perturbations["fit"].astype(str),
            "perts_tune": arrays.perturbations["tune"].astype(str),
            "perts_hold": arrays.perturbations["hold"].astype(str),
            "response_gene_ids": arrays.genes.astype(str),
        },
    )
    _write_json(
        context.outputs["construction_record"],
        {
            "schema_version": 1,
            "variant_id": context.config.variant_id,
            "bundle_digest": arrays.bundle_digest,
            "response_target_bundle_id": arrays.response_target_bundle_id,
            "source_digests": arrays.source_digests,
            "architecture": {
                "feature_dim": arrays.feature_dim,
                "hidden_dim": context.config.hidden_dim,
                "latent_dim": context.config.latent_dim,
                "architecture": context.config.architecture,
                "transformer_token_dim": context.config.transformer_token_dim,
                "transformer_heads": context.config.transformer_heads,
                "transformer_layers": context.config.transformer_layers,
                "value_rank": context.config.value_rank,
                "value_residual_scale": context.config.value_residual_scale,
                "activation": "SiLU_or_GELU_transformer",
                "normalization": "LayerNorm_then_output_L2",
            },
            "seed": context.config.seed,
            "family64_scale": context.config.family64_scale,
            "historical_implementation": {
                "commit": HISTORICAL_SOURCE_COMMIT,
                "sources": list(HISTORICAL_MODEL_SOURCES),
            },
            "memory": {
                "split": "fit",
                "rows": int(arrays.feature["fit"].shape[0]),
                "feature_width": arrays.feature_dim,
                "response_width": int(arrays.genes.size),
            },
            "initialized_parameter_digests": initialized_parameter_digests(model),
            "construction_diagnostics": {
                "all_arrays_finite": True,
                "perturbation_axes_aligned": True,
            },
        },
    )


@train(config=HopfieldTrainingConfig)
def train_hopfield(context: StageContext[HopfieldTrainingConfig]) -> None:
    """Train and select the v1938 encoder without receiving hold response truth."""

    started = time.perf_counter()
    arrays = _arrays(context)
    device = resolve_device(context.config.device)
    initialized, model = load_checkpoint(
        context.inputs["initialized_encoder"], device=torch.device("cpu")
    )
    capacity = require_hopfield_training_capacity(
        model,
        arrays,
        context.config,
        device,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if initialized["bundle_digest"] != arrays.bundle_digest:
        raise HopfieldInputError("initialized encoder names another input bundle")
    model, history, optimizer, selected_epoch, final_optimizer_state = (
        train_v1938_encoder(
            model,
            arrays,
            context.config,
            device=device,
            record_score=context.metrics["tune_coefficient_correlation"].record,
            checkpoint_directory=context.outputs["checkpoints"],
        )
    )
    accepted = dict(initialized)
    accepted["epoch"] = selected_epoch
    accepted["state_dict"] = {
        name: value.detach().cpu() for name, value in model.state_dict().items()
    }
    context.outputs["model"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(accepted, context.outputs["model"])
    save_resume_state(
        context.outputs["resume_state"],
        ResumeState(
            optimizer_state=final_optimizer_state,
            main_process_rng=capture_main_process_rng(
                context.numpy_generators,
                capture_legacy_global=True,
            ),
            dataloader=DataLoaderResumeState(
                configuration=DataLoaderConfiguration(workers=0),
                state_dict={"epoch": context.config.epochs},
            ),
        ),
    )
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    record = {
        "schema_version": 1,
        "variant_id": initialized["variant_id"],
        "bundle_digest": arrays.bundle_digest,
        "response_target_bundle_id": arrays.response_target_bundle_id,
        "configuration": context.config.model_dump(mode="json"),
        "seed": int(initialized["seed"]),
        "history": history,
        "checkpoint_decisions": {
            "selected_epoch": selected_epoch,
            "criterion": (
                "fixed final epoch"
                if context.config.checkpoint_selection == "final"
                else "maximum tune coefficient rowwise mean correlation"
            ),
            "monitor_metric": context.config.monitor_metric,
            "hold_response_access": False,
        },
        "runtime_seconds": time.perf_counter() - started,
        "peak_gpu_memory_bytes": peak_memory,
        "cuda_capacity": capacity.as_dict() if capacity is not None else None,
        "device": str(device),
        "final_weights_sha256": sha256_file(context.outputs["model"]),
    }
    _write_json(context.outputs["training_record"], record)
    context.outputs["training_log"].parent.mkdir(parents=True, exist_ok=True)
    context.outputs["training_log"].write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in history) + "\n",
        encoding="utf-8",
    )


@build(config=HopfieldInferenceConfig)
def infer_hopfield(context: StageContext[HopfieldInferenceConfig]) -> None:
    """Load the accepted checkpoint and emit ordered predictions without refitting."""

    arrays = _arrays(context)
    device = resolve_device(context.config.device)
    checkpoint, model = load_checkpoint(context.inputs["model"], device=device)
    if checkpoint.get("feature_dim") != arrays.feature_dim:
        raise HopfieldInputError(
            f"checkpoint feature dimension ({checkpoint.get('feature_dim')}) "
            f"differs from input descriptors ({arrays.feature_dim})"
        )
    model.eval()
    predictions, coefficient_predictions, attention = predict_raw_gene_readout(
        model, arrays, context.config, device=device
    )
    write_npz_compressed_atomic(
        context.outputs["predictions"],
        {
            **{f"pred_{split}": predictions[split] for split in SPLITS},
            **{
                f"coeff_pred_{split}": coefficient_predictions[split]
                for split in SPLITS
            },
            **{
                f"perts_{split}": arrays.perturbations[split].astype(str)
                for split in SPLITS
            },
            "response_gene_ids": arrays.genes.astype(str),
        },
    )
    _write_json(
        context.outputs["attention"],
        {
            "schema_version": 1,
            "bundle_digest": arrays.bundle_digest,
            "device": str(device),
            "memory_split": context.config.memory_split,
            "requested_topk": PREDICTION_TOPK,
            "effective_topk": min(PREDICTION_TOPK, int(arrays.feature["fit"].shape[0])),
            "temperature": PREDICTION_TEMPERATURE,
            "splits": attention,
        },
    )


@diagnostic(config=HopfieldDiagnosticConfig)
def diagnose_hopfield(
    context: StageContext[HopfieldDiagnosticConfig],
) -> None:
    """Inspect frozen arrays, checkpoint, and predictions without changing state."""

    before = {
        name: sha256_file(context.inputs[name])
        for name in ("model", "predictions", "response_targets")
    }
    arrays = _arrays(context)
    training = json.loads(context.inputs["training_record"].read_text(encoding="utf-8"))
    attention = json.loads(context.inputs["attention"].read_text(encoding="utf-8"))
    with np.load(context.inputs["predictions"], allow_pickle=False) as prediction:
        response = {
            split: {
                "pearson_delta": (
                    pearson_delta(
                        np.asarray(prediction[f"pred_{split}"], dtype=np.float32),
                        arrays.matched_delta[split],
                    )
                    if split in {"fit", "tune"}
                    else None
                ),
                "finite_fraction": float(
                    np.isfinite(prediction[f"pred_{split}"]).mean()
                ),
            }
            for split in context.config.expected_splits
        }
        coefficient = {
            split: {
                "rowwise_mean_correlation": (
                    rowwise_mean_correlation(
                        np.asarray(prediction[f"coeff_pred_{split}"], dtype=np.float32),
                        arrays.coefficient[split],
                    )
                    if split in {"fit", "tune"}
                    else None
                ),
                "finite_fraction": float(
                    np.isfinite(prediction[f"coeff_pred_{split}"]).mean()
                ),
            }
            for split in context.config.expected_splits
        }
    after = {
        name: sha256_file(context.inputs[name])
        for name in ("model", "predictions", "response_targets")
    }
    _write_json(
        context.outputs["diagnostics"],
        {
            "schema_version": 1,
            "bundle_digest": arrays.bundle_digest,
            "retrieval": {
                "memory_split": "fit",
                "topk": PREDICTION_TOPK,
                "temperature": PREDICTION_TEMPERATURE,
                "attention": attention["splits"],
            },
            "coefficient": {
                "coordinate_count": int(arrays.coefficient["fit"].shape[1]),
                "splits": coefficient,
            },
            "response": response,
            "splits": {
                split: {
                    "rows": int(arrays.feature[split].shape[0]),
                    "perturbation_axis_sha256": typed_array_sha256(
                        arrays.perturbations[split].astype("U")
                    ),
                }
                for split in SPLITS
            },
            "runtime": {
                "seconds": training["runtime_seconds"],
                "device": training["device"],
            },
            "memory": {
                "peak_gpu_memory_bytes": training["peak_gpu_memory_bytes"],
                "fit_memory_rows": int(arrays.feature["fit"].shape[0]),
            },
            "failures": [],
            "input_digests_before": before,
            "input_digests_after": after,
            "model_state_unchanged": before == after,
        },
    )


def _prediction_payload(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one hold prediction and both ordered axes from a baseline artifact."""

    with np.load(path, allow_pickle=True) as archive:
        prediction_key = (
            "pred_hold" if "pred_hold" in archive.files else "pred_hold_proxy"
        )
        perturbation_key = (
            "perts_hold" if "perts_hold" in archive.files else "perts_hold_proxy"
        )
        gene_key = (
            "response_gene_ids" if "response_gene_ids" in archive.files else "genes_hvg"
        )
        return (
            np.asarray(archive[prediction_key], dtype=np.float32),
            np.asarray(archive[perturbation_key]).astype(str),
            np.asarray(archive[gene_key]).astype(str),
        )


@eval(config=HopfieldEvaluationConfig)
def evaluate_hopfield(context: StageContext[HopfieldEvaluationConfig]) -> None:
    """Score candidate and baselines on the same canonical global-control truth."""

    if "model" in context.inputs:
        context.inputs["model"].open("rb").close()
    if "test" in context.inputs:
        context.inputs["test"].open("rb").close()
    truth, truth_perts, truth_genes, response_target_bundle_id = (
        load_global_control_scoring_truth(
            context.inputs["scoring_truth"],
            context.inputs["response_targets_metadata"],
        )
    )
    reports: dict[str, dict[str, Any]] = {}
    comparisons = [("candidate", "candidate_predictions")]
    comparisons.extend(
        (label, input_name)
        for label, input_name in (
            ("original_phase1", "original_phase1_predictions"),
            ("mil_stack_bridge", "mil_stack_bridge_predictions"),
        )
        if input_name in context.inputs
    )
    scoring_function, scoring_device = resolve_pearson_delta_evaluator(
        context.config.evaluator
    )
    for label, input_name in comparisons:
        prediction, perturbations, genes = _prediction_payload(
            context.inputs[input_name]
        )
        if not np.array_equal(perturbations, truth_perts):
            raise HopfieldInputError(
                f"{label} perturbation order differs from scoring truth"
            )
        if not np.array_equal(genes, truth_genes):
            raise HopfieldInputError(
                f"{label} response-gene order differs from scoring truth"
            )
        if prediction.shape != truth.shape:
            raise HopfieldInputError(
                f"{label} prediction shape differs from scoring truth"
            )
        score, scoring_function, scoring_device = score_pearson_delta(
            prediction,
            truth,
            evaluator=context.config.evaluator,
        )
        if not np.isfinite(score):
            raise HopfieldInputError(f"{label} PearsonDelta is not finite")
        reports[label] = {
            "pearson_delta": score,
            "prediction_sha256": typed_array_sha256(prediction),
            "prediction_file_sha256": sha256_file(context.inputs[input_name]),
        }
        if label == "candidate":
            write_npz_compressed_atomic(
                context.outputs["predictions"],
                {
                    "pred_hold": prediction,
                    "perts_hold": perturbations.astype(str),
                    "response_gene_ids": genes.astype(str),
                },
            )
    candidate_score = float(reports["candidate"]["pearson_delta"])
    report = {
        "schema_version": 1,
        "response_target_bundle_id": response_target_bundle_id,
        "metric": "PearsonDelta",
        "scoring_function": scoring_function,
        "scoring_device": scoring_device,
        "configured_evaluator": context.config.evaluator,
        "scoring_surface": CANONICAL_SCORING_SURFACE,
        "scoring_shape": list(truth.shape),
        **reports,
        "pearson_delta_deltas": {
            f"candidate_minus_{label}": candidate_score
            - float(reports[label]["pearson_delta"])
            for label in ("original_phase1", "mil_stack_bridge")
            if label in reports
        },
    }
    _write_json(context.outputs["evaluation_report"], report)
