"""Expose Modular Multi-Tower Prior Hopfield lifecycle as VIPER stages."""

from __future__ import annotations

import json
from collections.abc import Mapping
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

from rico.domain.hopfield import (
    CANONICAL_EVALUATOR,
    CANONICAL_SCORING_SURFACE,
    HopfieldDiagnosticConfig,
    HopfieldInputError,
    load_global_control_scoring_truth,
    resolve_device,
)
from rico.domain.multi_tower_hopfield import (
    PRIOR_NAMES,
    MultiTowerHopfieldConstructionConfig,
    MultiTowerHopfieldEvaluationConfig,
    MultiTowerHopfieldInferenceConfig,
    MultiTowerHopfieldNetwork,
    MultiTowerHopfieldTrainingConfig,
    load_multi_tower_hopfield_inputs,
    predict_multi_tower_hopfield,
    train_multi_tower_model,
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


def _extract_inputs_bundle(context_inputs: Mapping[str, Path]) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], Any]:
    """Helper to load all multi-tower hopfield arrays from stage context inputs."""
    catalog_priors = [name for name in PRIOR_NAMES if name != "ctrl_cluster_prob"]
    priors_paths = {name: context_inputs[name] for name in catalog_priors if name in context_inputs}
    ctrl19_path = context_inputs.get("ctrl19_holdout")
    return load_multi_tower_hopfield_inputs(
        gene_catalog_path=context_inputs["gene_catalog"],
        core83_path=context_inputs["core83"],
        priors_paths=priors_paths,
        ctrl19_holdout_path=ctrl19_path,
        response_targets_path=context_inputs["response_targets"],
        response_targets_metadata_path=context_inputs["response_targets_metadata"],
    )


@build(config=MultiTowerHopfieldConstructionConfig)
def construct_multi_tower_hopfield(
    context: StageContext[MultiTowerHopfieldConstructionConfig],
) -> None:
    """Initialize Multi-Tower Hopfield network architecture."""
    core_features, prior_features, _ = _extract_inputs_bundle(context.inputs)
    core_dim = int(core_features["fit"].shape[1])
    prior_dims = {name: int(prior_features[name]["fit"].shape[1]) for name in prior_features}

    torch.manual_seed(context.config.seed)
    model = MultiTowerHopfieldNetwork(
        prior_dims=prior_dims,
        core_dim=core_dim,
        tower_dim=context.config.tower_dim,
        tower_hidden=context.config.tower_hidden,
        prior_latent_dim=context.config.prior_latent_dim,
        encoder_hidden=context.config.encoder_hidden,
        latent_dim=context.config.latent_dim,
        fusion_mode=context.config.fusion_mode,
    )

    checkpoint_payload = {
        "schema_version": 1,
        "fusion_mode": context.config.fusion_mode,
        "core_dim": core_dim,
        "prior_dims": prior_dims,
        "tower_dim": context.config.tower_dim,
        "tower_hidden": context.config.tower_hidden,
        "prior_latent_dim": context.config.prior_latent_dim,
        "encoder_hidden": context.config.encoder_hidden,
        "latent_dim": context.config.latent_dim,
        "seed": context.config.seed,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(checkpoint_payload, context.outputs["initialized_encoder"])
    _write_json(
        context.outputs["construction_record"],
        {
            "fusion_mode": context.config.fusion_mode,
            "core_dim": core_dim,
            "prior_dims": prior_dims,
            "tower_dim": context.config.tower_dim,
            "tower_hidden": context.config.tower_hidden,
            "prior_latent_dim": context.config.prior_latent_dim,
            "encoder_hidden": context.config.encoder_hidden,
            "latent_dim": context.config.latent_dim,
            "seed": context.config.seed,
        },
    )


@train(config=MultiTowerHopfieldTrainingConfig)
def train_multi_tower_hopfield(
    context: StageContext[MultiTowerHopfieldTrainingConfig],
) -> None:
    """Train Multi-Tower Hopfield network using Dual KL objective."""
    device = resolve_device(context.config.device)
    init_state = torch.load(context.inputs["initialized_encoder"], map_location=device, weights_only=True)

    model = MultiTowerHopfieldNetwork(
        prior_dims=init_state["prior_dims"],
        core_dim=int(init_state["core_dim"]),
        tower_dim=int(init_state["tower_dim"]),
        tower_hidden=int(init_state["tower_hidden"]),
        prior_latent_dim=int(init_state["prior_latent_dim"]),
        encoder_hidden=int(init_state["encoder_hidden"]),
        latent_dim=int(init_state["latent_dim"]),
        fusion_mode=init_state["fusion_mode"],
    )
    model.load_state_dict(init_state["state_dict"])

    core_features, prior_features, arrays = _extract_inputs_bundle(context.inputs)
    checkpoint_dir = context.outputs["checkpoints"]

    best_model, history, best_epoch, metrics, final_optimizer_state = train_multi_tower_model(
        model=model,
        core_features=core_features,
        prior_features=prior_features,
        arrays=arrays,
        config=context.config,
        device=device,
        checkpoint_directory=checkpoint_dir,
    )

    torch.save(
        {
            "schema_version": 1,
            "fusion_mode": context.config.fusion_mode,
            "core_dim": init_state["core_dim"],
            "prior_dims": init_state["prior_dims"],
            "tower_dim": init_state["tower_dim"],
            "tower_hidden": init_state["tower_hidden"],
            "prior_latent_dim": init_state["prior_latent_dim"],
            "encoder_hidden": init_state["encoder_hidden"],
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
            "fusion_mode": context.config.fusion_mode,
            "best_epoch": best_epoch,
            **metrics,
        },
    )
    with context.outputs["training_log"].open("w") as f:
        for entry in history:
            f.write(json.dumps(entry) + "\n")


@build(config=MultiTowerHopfieldInferenceConfig)
def infer_multi_tower_hopfield(
    context: StageContext[MultiTowerHopfieldInferenceConfig],
) -> None:
    """Execute inference across all splits using Multi-Tower Hopfield network."""
    device = resolve_device(context.config.device)
    saved = torch.load(context.inputs["model"], map_location=device, weights_only=True)
    model = MultiTowerHopfieldNetwork(
        prior_dims=saved["prior_dims"],
        core_dim=int(saved["core_dim"]),
        tower_dim=int(saved["tower_dim"]),
        tower_hidden=int(saved["tower_hidden"]),
        prior_latent_dim=int(saved["prior_latent_dim"]),
        encoder_hidden=int(saved["encoder_hidden"]),
        latent_dim=int(saved["latent_dim"]),
        fusion_mode=saved["fusion_mode"],
    )
    model.load_state_dict(saved["state_dict"])

    core_features, prior_features, arrays = _extract_inputs_bundle(context.inputs)
    predictions, attention = predict_multi_tower_hopfield(
        model=model,
        core_features=core_features,
        prior_features=prior_features,
        arrays=arrays,
        config=context.config,
        device=device,
    )

    write_npz_compressed_atomic(
        context.outputs["predictions"],
        {
            "pred_fit": predictions["fit"],
            "pred_tune": predictions["tune"],
            "pred_hold": predictions["hold"],
            "perts_fit": arrays.perturbations["fit"],
            "perts_tune": arrays.perturbations["tune"],
            "perts_hold": arrays.perturbations["hold"],
            "response_gene_ids": arrays.genes,
        },
    )
    _write_json(context.outputs["attention"], attention)


@diagnostic(config=HopfieldDiagnosticConfig)
def diagnose_multi_tower_hopfield(
    context: StageContext[HopfieldDiagnosticConfig],
) -> None:
    """Record diagnostics for Multi-Tower Hopfield predictions."""
    with context.inputs["attention"].open() as f:
        attention = json.load(f)
    _write_json(context.outputs["diagnostics"], {"attention": attention})


@diagnostic(config=MultiTowerHopfieldEvaluationConfig)
def evaluate_multi_tower_hopfield(
    context: StageContext[MultiTowerHopfieldEvaluationConfig],
) -> None:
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
