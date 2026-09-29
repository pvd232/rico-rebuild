"""Train and infer asymmetric Q/K retrieval on frozen direct-SVD descriptors."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as functional
from pydantic import Field
from viper.config import BuildConfig, TrainConfig
from viper.randomness import capture_main_process_rng
from viper.resume import (
    DataLoaderConfiguration,
    DataLoaderResumeState,
    ResumeState,
    save_resume_state,
)
from viper.stages import StageContext, build, train

from rico.domain.cluster64 import load_cluster64_hopfield_arrays
from rico.domain.hopfield.inference import (
    _apply_dual_space_projection,
    _apply_prior_fusion,
    _apply_snr_weighting,
    _prepare_prior_fusion,
    _ridge_leave_one_out_prediction,
    _snr_weights,
)
from rico.domain.hopfield.model import configure_reproducible_torch
from rico.domain.hopfield.types import HopfieldInferenceConfig
from rico.domain.qkv_graph import (
    AsymmetricQKVRetriever,
    QKVGraphConfig,
    build_proxy_query_descriptors,
    build_retrieval_target,
    qkv_training_loss,
)
from rico.files import write_bytes_atomic, write_npz_compressed_atomic


class QKVTrainConfig(TrainConfig):
    """Configure the frozen-value asymmetric retrieval experiment."""

    seed: int = Field(default=123_457, ge=0)
    device: Literal["cpu", "cuda"] = "cuda"
    epochs: int = Field(default=90, gt=0)
    monitor_interval: int = Field(default=10, gt=0)
    learning_rate: float = Field(default=2.0e-4, gt=0.0)
    weight_decay: float = Field(default=1.0e-3, ge=0.0)
    gradient_clip: float = Field(default=5.0, gt=0.0)
    fast_cuda: bool = False

    d_model: int = Field(default=128, gt=0)
    nhead: int = Field(default=4, gt=0)
    transformer_layers: int = Field(default=2, gt=0)
    feedforward_dim: int = Field(default=256, gt=0)
    dropout: float = Field(default=0.10, ge=0.0, lt=1.0)
    latent_dim: int = Field(default=128, gt=0)
    temperature: float = Field(default=0.05, gt=0.0)
    topk: int = Field(default=960, gt=0)
    proxy_knn_k: int = Field(default=16, gt=0)
    proxy_temperature: float = Field(default=0.18, gt=0.0)
    retrieval_kl_weight: float = Field(default=1.0, ge=0.0)
    coefficient_weight: float = Field(default=1.0, ge=0.0)


class QKVInferenceConfig(BuildConfig):
    """Configure checkpoint-only QKV inference."""

    device: Literal["cpu", "cuda"] = "cuda"
    fast_cuda: bool = False


def _graph_config(config: QKVTrainConfig) -> QKVGraphConfig:
    return QKVGraphConfig(
        d_model=config.d_model,
        nhead=config.nhead,
        transformer_layers=config.transformer_layers,
        feedforward_dim=config.feedforward_dim,
        dropout=config.dropout,
        latent_dim=config.latent_dim,
        temperature=config.temperature,
        topk=config.topk,
        proxy_knn_k=config.proxy_knn_k,
        proxy_temperature=config.proxy_temperature,
        retrieval_kl_weight=config.retrieval_kl_weight,
        coefficient_weight=config.coefficient_weight,
    )


def _postprocess_config(
    train_config: QKVTrainConfig,
    infer_config: QKVInferenceConfig,
) -> HopfieldInferenceConfig:
    """Keep the successful direct-SVD readout/postprocessing policy fixed."""
    return HopfieldInferenceConfig(
        device=infer_config.device,
        fast_cuda=infer_config.fast_cuda,
        topk=960,
        adaptive_uncertainty_enabled=True,
        adaptive_tau_min=0.050,
        adaptive_tau_max=0.400,
        adaptive_theta=0.70,
        adaptive_kappa=25.0,
        dual_space_enabled=True,
        dual_space_base_weight=0.25,
        dual_space_ood_weight=0.40,
        dual_space_thresh=0.50,
        prior_fusion_enabled=True,
        prior_ridge_lambda=50.0,
        prior_feature_start=64,
        prior_feature_end=128,
        prior_prediction_space="coefficient",
        prior_blend_thresh=0.45,
        prior_blend_weight=0.30,
        residual_correction_enabled=True,
        residual_correction_mode="full_composite_loo",
        residual_ridge_lambda=25_000.0,
        residual_weight=0.15,
        snr_weighting_enabled=True,
        snr_alpha=0.25,
        snr_power=0.40,
    )


def _mean_row_correlation(
    prediction: torch.Tensor,
    truth: torch.Tensor,
) -> torch.Tensor:
    prediction = prediction - prediction.mean(dim=1, keepdim=True)
    truth = truth - truth.mean(dim=1, keepdim=True)
    return functional.cosine_similarity(prediction, truth, dim=1).mean()


def _fit_asymmetric_residual(
    *,
    model: AsymmetricQKVRetriever,
    fit_query_features: torch.Tensor,
    fit_key_features: torch.Tensor,
    memory_values: torch.Tensor,
    memory_coefficients: torch.Tensor,
    decoder: torch.Tensor,
    arrays,
    post: HopfieldInferenceConfig,
    device: torch.device,
) -> torch.Tensor:
    """Fit the baseline residual field using asymmetric FIT query/key retrieval."""
    query, key, weights, max_similarity = model.retrieval(
        fit_query_features,
        fit_key_features,
        mask_self=True,
    )
    raw_fit = weights @ memory_values
    coefficient_fit = weights @ memory_coefficients
    composite = _apply_dual_space_projection(
        raw_hop=raw_fit,
        coefficient_prediction=coefficient_fit,
        query=query,
        memory_embedding=key,
        arrays=arrays,
        config=post,
        split="fit",
        device=device,
        decoder=decoder,
        max_similarity=max_similarity,
    )

    prior_slice = slice(post.prior_feature_start, post.prior_feature_end)
    prior_features = fit_key_features[:, prior_slice]
    prior_coefficients = _ridge_leave_one_out_prediction(
        prior_features,
        memory_coefficients,
        post.prior_ridge_lambda,
    )
    prior_fit = prior_coefficients @ decoder.T
    normalized = functional.normalize(prior_features, p=2, dim=1)
    prior_similarity = normalized @ normalized.T
    rows = torch.arange(prior_similarity.shape[0], device=device)
    prior_similarity[rows, rows] = -1.0e9
    max_sim = prior_similarity.max(dim=1, keepdim=True).values
    gate = post.prior_blend_weight * torch.sigmoid(
        post.prior_blend_thresh - max_sim
    )
    residuals_fit = memory_values - (
        (1.0 - gate) * composite + gate * prior_fit
    )

    eye = torch.eye(
        fit_key_features.shape[1],
        device=device,
        dtype=fit_key_features.dtype,
    )
    return torch.linalg.solve(
        fit_key_features.T @ fit_key_features
        + post.residual_ridge_lambda * eye,
        fit_key_features.T @ residuals_fit,
    )


def _write_json(path: Path, payload: dict[str, object]) -> None:
    write_bytes_atomic(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
    )


@train(config=QKVTrainConfig)
def train_qkv_graph(context: StageContext[QKVTrainConfig]) -> None:
    """Train and select Q/K encoders using FIT responses and TUNE monitoring."""
    started = time.perf_counter()
    device = torch.device(context.config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("QKV CUDA run requested but CUDA is unavailable")

    configure_reproducible_torch(
        context.config.seed,
        device,
        fast_cuda=context.config.fast_cuda,
    )
    if device.type == "cuda" and not context.config.fast_cuda:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.cuda.reset_peak_memory_stats(device)

    arrays = load_cluster64_hopfield_arrays(
        cluster64_descriptors_path=context.inputs["cluster64_descriptors"],
        response_targets_path=context.inputs["response_targets"],
        response_targets_metadata_path=context.inputs["response_targets_metadata"],
    )
    graph = _graph_config(context.config)
    proxy = build_proxy_query_descriptors(
        arrays.feature["fit"],
        arrays.feature["tune"],
        arrays.feature["hold"],
        config=graph,
    )
    rich_fit = torch.as_tensor(
        arrays.feature["fit"], device=device, dtype=torch.float32
    )
    query_fit = torch.as_tensor(
        proxy["fit"], device=device, dtype=torch.float32
    )
    query_tune = torch.as_tensor(
        proxy["tune"], device=device, dtype=torch.float32
    )
    coefficients_fit = torch.as_tensor(
        arrays.coefficient["fit"], device=device, dtype=torch.float32
    )
    coefficients_tune = torch.as_tensor(
        arrays.coefficient["tune"], device=device, dtype=torch.float32
    )

    model = AsymmetricQKVRetriever(graph).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=context.config.learning_rate,
        weight_decay=context.config.weight_decay,
        fused=device.type == "cuda",
    )
    target = build_retrieval_target(coefficients_fit, graph)

    best_score = float("-inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, context.config.epochs + 1):
        model.train()
        loss, parts = qkv_training_loss(
            model,
            query_features=query_fit,
            key_features=rich_fit,
            coefficients=coefficients_fit,
            config=graph,
            target=target,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), context.config.gradient_clip
        )
        optimizer.step()

        if (
            epoch != 1
            and epoch % context.config.monitor_interval != 0
            and epoch != context.config.epochs
        ):
            continue

        model.eval()
        with torch.no_grad():
            _, _, tune_weights, _ = model.retrieval(
                query_tune,
                rich_fit,
                mask_self=False,
            )
            tune_prediction = tune_weights @ coefficients_fit
            tune_score = float(
                _mean_row_correlation(
                    tune_prediction,
                    coefficients_tune,
                ).detach().cpu()
            )
        context.metrics["tune_coefficient_correlation"].record(
            tune_score,
            epoch=epoch,
            step=epoch,
        )
        history.append(
            {
                "epoch": float(epoch),
                "loss": float(loss.detach().cpu()),
                "retrieval_kl": float(parts["retrieval_kl"].detach().cpu()),
                "coefficient_loss": float(
                    parts["coefficient_loss"].detach().cpu()
                ),
                "tune_coefficient_row_correlation": tune_score,
            }
        )
        if tune_score > best_score:
            best_score = tune_score
            best_epoch = epoch
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("QKV training did not produce a checkpoint")
    model.load_state_dict(best_state)

    context.outputs["model"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 1,
            "seed": context.config.seed,
            "selected_epoch": best_epoch,
            "configuration": context.config.model_dump(mode="json"),
            "state_dict": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
        },
        context.outputs["model"],
    )
    save_resume_state(
        context.outputs["resume_state"],
        ResumeState(
            optimizer_state=optimizer.state_dict(),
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
            "schema_version": 1,
            "selected_epoch": best_epoch,
            "selected_tune_coefficient_row_correlation": best_score,
            "history": history,
            "runtime_seconds": time.perf_counter() - started,
            "peak_gpu_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else 0
            ),
            "frozen_upstream": True,
            "hold_prediction_access": False,
        },
    )


@build(config=QKVInferenceConfig)
def infer_qkv_graph(context: StageContext[QKVInferenceConfig]) -> None:
    """Infer all splits from a selected QKV checkpoint without refitting."""
    device = torch.device(context.config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("QKV CUDA inference requested but CUDA is unavailable")

    checkpoint = torch.load(
        context.inputs["model"],
        map_location=device,
        weights_only=True,
    )
    train_config = QKVTrainConfig.model_validate(checkpoint["configuration"])
    configure_reproducible_torch(
        int(checkpoint["seed"]),
        device,
        fast_cuda=context.config.fast_cuda,
    )
    if device.type == "cuda" and not context.config.fast_cuda:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.cuda.reset_peak_memory_stats(device)

    arrays = load_cluster64_hopfield_arrays(
        cluster64_descriptors_path=context.inputs["cluster64_descriptors"],
        response_targets_path=context.inputs["response_targets"],
        response_targets_metadata_path=context.inputs["response_targets_metadata"],
    )
    graph = _graph_config(train_config)
    proxy = build_proxy_query_descriptors(
        arrays.feature["fit"],
        arrays.feature["tune"],
        arrays.feature["hold"],
        config=graph,
    )
    rich_fit = torch.as_tensor(
        arrays.feature["fit"], device=device, dtype=torch.float32
    )
    query = {
        split: torch.as_tensor(proxy[split], device=device, dtype=torch.float32)
        for split in ("fit", "tune", "hold")
    }
    memory_coefficients = torch.as_tensor(
        arrays.coefficient["fit"], device=device, dtype=torch.float32
    )
    memory_values = torch.as_tensor(
        arrays.matched_delta["fit"], device=device, dtype=torch.float32
    )
    decoder = torch.as_tensor(
        arrays.response_decoder, device=device, dtype=torch.float32
    )

    model = AsymmetricQKVRetriever(graph).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    post = _postprocess_config(train_config, context.config)
    prior_state = _prepare_prior_fusion(
        rich_fit,
        memory_values,
        arrays,
        post,
        device,
        decoder,
    )
    with torch.no_grad():
        residual_weights = _fit_asymmetric_residual(
            model=model,
            fit_query_features=query["fit"],
            fit_key_features=rich_fit,
            memory_values=memory_values,
            memory_coefficients=memory_coefficients,
            decoder=decoder,
            arrays=arrays,
            post=post,
            device=device,
        )
        snr_weights = _snr_weights(memory_values, post)
        key_embedding = model.key_encoder(rich_fit)

        predictions: dict[str, np.ndarray] = {}
        coefficient_predictions: dict[str, np.ndarray] = {}
        attention_summary: dict[str, dict[str, float]] = {}

        for split in ("fit", "tune", "hold"):
            query_embedding = model.query_encoder(query[split])
            weights, max_similarity = model.attention_from_embeddings(
                query_embedding,
                key_embedding,
                mask_self=(split == "fit"),
            )
            raw_prediction = weights @ memory_values
            coefficient_prediction = weights @ memory_coefficients
            prediction = _apply_dual_space_projection(
                raw_hop=raw_prediction,
                coefficient_prediction=coefficient_prediction,
                query=query_embedding,
                memory_embedding=key_embedding,
                arrays=arrays,
                config=post,
                split=split,
                device=device,
                decoder=decoder,
                max_similarity=max_similarity,
            )
            if split == "hold":
                prediction = prediction + torch.as_tensor(
                    arrays.gene_shift["hold"],
                    device=device,
                    dtype=prediction.dtype,
                )
            prediction = _apply_prior_fusion(
                prediction=prediction,
                query_features=query[split],
                arrays=arrays,
                config=post,
                split=split,
                prior_state=prior_state,
            )
            prediction = prediction + post.residual_weight * (
                query[split] @ residual_weights
            )
            prediction = _apply_snr_weighting(prediction, snr_weights)

            entropy = -(
                weights * torch.log(weights.clamp_min(1.0e-8))
            ).sum(dim=1)
            predictions[split] = (
                prediction.detach().cpu().numpy().astype(np.float32)
            )
            coefficient_predictions[split] = (
                coefficient_prediction.detach().cpu().numpy().astype(np.float32)
            )
            attention_summary[split] = {
                "entropy_mean": float(entropy.mean().cpu()),
                "effective_support_mean": float(torch.exp(entropy).mean().cpu()),
                "max_weight_mean": float(weights.max(dim=1).values.mean().cpu()),
                "max_similarity_mean": float(max_similarity.mean().cpu()),
            }

    write_npz_compressed_atomic(
        context.outputs["predictions"],
        {
            **{f"pred_{split}": predictions[split] for split in predictions},
            **{
                f"coeff_pred_{split}": coefficient_predictions[split]
                for split in coefficient_predictions
            },
            **{
                f"perts_{split}": arrays.perturbations[split].astype(str)
                for split in ("fit", "tune", "hold")
            },
            "response_gene_ids": arrays.genes.astype(str),
        },
    )
    _write_json(
        context.outputs["inference_record"],
        {
            "schema_version": 1,
            "selected_epoch": int(checkpoint["selected_epoch"]),
            "attention": attention_summary,
            "frozen_upstream": True,
            "recomputed_direct_svd": False,
            "peak_gpu_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else 0
            ),
        },
    )
