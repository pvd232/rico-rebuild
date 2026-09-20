"""Expose End-to-End Hopfield lifecycle as VIPER stages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from viper.randomness import capture_main_process_rng
from viper.resume import (
    DataLoaderConfiguration,
    DataLoaderResumeState,
    ResumeState,
    save_resume_state,
)
from viper.stages import StageContext, build, diagnostic, train

from rico.domain.e2e_hopfield import (
    EndToEndHopfieldConstructionConfig,
    EndToEndHopfieldEvaluationConfig,
    EndToEndHopfieldInferenceConfig,
    EndToEndHopfieldNetwork,
    EndToEndHopfieldTrainingConfig,
    predict_e2e_hopfield,
    train_e2e_hopfield_model,
)
from rico.domain.hopfield import (
    CANONICAL_EVALUATOR,
    CANONICAL_SCORING_SURFACE,
    HopfieldDiagnosticConfig,
    HopfieldInputError,
    load_global_control_scoring_truth,
    load_hopfield_arrays,
    resolve_device,
)
from rico.eval.metrics import pearson_delta
from rico.files import write_bytes_atomic, write_npz_compressed_atomic
from rico.hashing import sha256_file, typed_array_sha256


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write deterministic JSON through atomic file boundary."""
    write_bytes_atomic(
        path,
        json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"),
    )


def _load_arrays_from_context(context: StageContext[Any]) -> Any:
    """Load Hopfield arrays from declared stage inputs."""
    return load_hopfield_arrays(
        core83_path=context.inputs["unrotated_descriptors"],
        response40_path=context.inputs["unrotated_descriptors"],  # dummy reference matching schema
        family64_path=context.inputs["unrotated_descriptors"],
        response_targets_path=context.inputs["response_targets"],
        response_targets_metadata_path=context.inputs["response_targets_metadata"],
    )


@build(config=EndToEndHopfieldConstructionConfig)
def construct_e2e_hopfield(context: StageContext[EndToEndHopfieldConstructionConfig]) -> None:
    """Initialize End-to-End Hopfield network architecture."""
    with np.load(context.inputs["unrotated_descriptors"], allow_pickle=True) as archive:
        desc_fit = np.asarray(archive["descriptors_fit"], dtype=np.float32)
        in_dim = int(desc_fit.shape[1])

    model = EndToEndHopfieldNetwork(
        in_dim=in_dim,
        hidden_dim=context.config.hidden_dim,
        latent_dim=context.config.latent_dim,
    )
    checkpoint_payload = {
        "schema_version": 1,
        "in_dim": in_dim,
        "hidden_dim": context.config.hidden_dim,
        "latent_dim": context.config.latent_dim,
        "seed": context.config.seed,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(checkpoint_payload, context.outputs["initialized_encoder"])
    _write_json(
        context.outputs["construction_record"],
        {
            "in_dim": in_dim,
            "hidden_dim": context.config.hidden_dim,
            "latent_dim": context.config.latent_dim,
            "seed": context.config.seed,
        },
    )


@train(config=EndToEndHopfieldTrainingConfig)
def train_e2e_hopfield(context: StageContext[EndToEndHopfieldTrainingConfig]) -> None:
    """Train End-to-End Hopfield network with selectable loss variant."""
    device = resolve_device(context.config.device)
    init_state = torch.load(context.inputs["initialized_encoder"], map_location=device, weights_only=True)
    model = EndToEndHopfieldNetwork(
        in_dim=int(init_state["in_dim"]),
        hidden_dim=int(init_state["hidden_dim"]),
        latent_dim=int(init_state["latent_dim"]),
    )
    model.load_state_dict(init_state["state_dict"])

    # Load descriptors and response targets
    with np.load(context.inputs["unrotated_descriptors"], allow_pickle=True) as archive:
        features = {
            "fit": np.asarray(archive["descriptors_fit"], dtype=np.float32),
            "tune": np.asarray(archive["descriptors_tune"], dtype=np.float32),
            "hold": np.asarray(archive["descriptors_hold_proxy"], dtype=np.float32),
        }
        perts = {
            "fit": np.asarray(archive["perts_fit"]).astype(str),
            "tune": np.asarray(archive["perts_tune"]).astype(str),
            "hold": np.asarray(archive["perts_hold"]).astype(str),
        }

    with np.load(context.inputs["response_targets"], allow_pickle=False) as targets:
        coefficients = {
            "fit": np.asarray(targets["coefficient_targets_fit"], dtype=np.float32),
            "tune": np.asarray(targets["coefficient_targets_tune"], dtype=np.float32),
        }
        matched_deltas = {
            "fit": np.asarray(targets["matched_delta_fit"], dtype=np.float32),
            "tune": np.asarray(targets["matched_delta_tune"], dtype=np.float32),
        }
        gene_shift = {
            "fit": np.asarray(targets["gene_shift_fit"], dtype=np.float32),
            "tune": np.asarray(targets["gene_shift_tune"], dtype=np.float32),
            "hold": np.asarray(targets["gene_shift_hold"], dtype=np.float32),
        }
        genes = np.asarray(targets["response_gene_ids"]).astype(str)

    arrays = type("HopfieldArraysWrapper", (), {
        "feature": features,
        "coefficient": coefficients,
        "matched_delta": matched_deltas,
        "gene_shift": gene_shift,
        "perturbations": perts,
        "genes": genes,
        "bundle_digest": "e2e_hopfield_digest",
    })()

    checkpoint_dir = context.outputs["checkpoints"]
    best_model, history, best_epoch, metrics, final_optimizer_state = train_e2e_hopfield_model(
        model=model,
        arrays=arrays,  # pyright: ignore[reportArgumentType]
        config=context.config,
        device=device,
        checkpoint_directory=checkpoint_dir,
    )

    torch.save(
        {
            "schema_version": 1,
            "loss_id": context.config.loss_id,
            "in_dim": init_state["in_dim"],
            "hidden_dim": init_state["hidden_dim"],
            "latent_dim": init_state["latent_dim"],
            "best_epoch": best_epoch,
            "state_dict": {k: v.detach().cpu() for k, v in best_model.state_dict().items()},
        },
        context.outputs["model"],
    )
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
    _write_json(
        context.outputs["training_record"],
        {
            "loss_id": context.config.loss_id,
            "best_epoch": best_epoch,
            **metrics,
        },
    )
    with context.outputs["training_log"].open("w") as f:
        for entry in history:
            f.write(json.dumps(entry) + "\n")


@build(config=EndToEndHopfieldInferenceConfig)
def infer_e2e_hopfield(context: StageContext[EndToEndHopfieldInferenceConfig]) -> None:
    """Execute inference across all splits."""
    device = resolve_device(context.config.device)
    saved = torch.load(context.inputs["model"], map_location=device, weights_only=True)
    model = EndToEndHopfieldNetwork(
        in_dim=int(saved["in_dim"]),
        hidden_dim=int(saved["hidden_dim"]),
        latent_dim=int(saved["latent_dim"]),
    )
    model.load_state_dict(saved["state_dict"])

    with np.load(context.inputs["unrotated_descriptors"], allow_pickle=True) as archive:
        features = {
            "fit": np.asarray(archive["descriptors_fit"], dtype=np.float32),
            "tune": np.asarray(archive["descriptors_tune"], dtype=np.float32),
            "hold": np.asarray(archive["descriptors_hold_proxy"], dtype=np.float32),
        }
        perts = {
            "fit": np.asarray(archive["perts_fit"]).astype(str),
            "tune": np.asarray(archive["perts_tune"]).astype(str),
            "hold": np.asarray(archive["perts_hold"]).astype(str),
        }

    with np.load(context.inputs["response_targets"], allow_pickle=False) as targets:
        matched_deltas = {
            "fit": np.asarray(targets["matched_delta_fit"], dtype=np.float32),
            "tune": np.asarray(targets["matched_delta_tune"], dtype=np.float32),
        }
        gene_shift = {
            "fit": np.asarray(targets["gene_shift_fit"], dtype=np.float32),
            "tune": np.asarray(targets["gene_shift_tune"], dtype=np.float32),
            "hold": np.asarray(targets["gene_shift_hold"], dtype=np.float32),
        }
        genes = np.asarray(targets["response_gene_ids"]).astype(str)

    arrays = type("HopfieldArraysWrapper", (), {
        "feature": features,
        "matched_delta": matched_deltas,
        "gene_shift": gene_shift,
        "perturbations": perts,
        "genes": genes,
    })()

    predictions, attention = predict_e2e_hopfield(
        model=model,
        arrays=arrays,  # pyright: ignore[reportArgumentType]
        config=context.config,
        device=device,
    )

    write_npz_compressed_atomic(
        context.outputs["predictions"],
        {
            "pred_fit": predictions["fit"],
            "pred_tune": predictions["tune"],
            "pred_hold": predictions["hold"],
            "perts_fit": perts["fit"],
            "perts_tune": perts["tune"],
            "perts_hold": perts["hold"],
            "response_gene_ids": genes,
        },
    )
    _write_json(context.outputs["attention"], attention)


@diagnostic(config=HopfieldDiagnosticConfig)
def diagnose_e2e_hopfield(context: StageContext[HopfieldDiagnosticConfig]) -> None:
    """Record diagnostics for End-to-End Hopfield predictions."""
    with context.inputs["attention"].open() as f:
        attention = json.load(f)
    _write_json(context.outputs["diagnostics"], {"attention": attention})


@diagnostic(config=EndToEndHopfieldEvaluationConfig)
def evaluate_e2e_hopfield(context: StageContext[EndToEndHopfieldEvaluationConfig]) -> None:
    """Evaluate candidate hold predictions against canonical benchmark truth."""
    truth, truth_perts, truth_genes, response_target_bundle_id = (
        load_global_control_scoring_truth(
            context.inputs["scoring_truth"],
            context.inputs["response_targets_metadata"],
        )
    )
    with np.load(context.inputs["candidate_predictions"], allow_pickle=True) as archive:
        pred_hold = np.asarray(archive["pred_hold"], dtype=np.float32)
        perts_hold = np.asarray(archive["perts_hold"]).astype(str)
        genes = np.asarray(archive["response_gene_ids"]).astype(str)

    if not np.array_equal(perts_hold, truth_perts):
        raise HopfieldInputError("Candidate perturbation order differs from scoring truth")
    if not np.array_equal(genes, truth_genes):
        raise HopfieldInputError("Candidate gene order differs from scoring truth")

    score = float(pearson_delta(pred_hold, truth))
    report = {
        "schema_version": 1,
        "response_target_bundle_id": response_target_bundle_id,
        "metric": "PearsonDelta",
        "scoring_function": CANONICAL_EVALUATOR,
        "scoring_surface": CANONICAL_SCORING_SURFACE,
        "scoring_shape": list(truth.shape),
        "candidate": {
            "pearson_delta": score,
            "prediction_sha256": typed_array_sha256(pred_hold),
            "prediction_file_sha256": sha256_file(context.inputs["candidate_predictions"]),
        },
    }
    write_npz_compressed_atomic(
        context.outputs["predictions"],
        {
            "pred_hold": pred_hold,
            "perts_hold": perts_hold,
            "response_gene_ids": genes,
        },
    )
    _write_json(context.outputs["evaluation_report"], report)
