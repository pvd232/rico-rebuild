"""Continuous Hopfield associative memory retrieval and dual-space inference."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional

from rico.domain.hopfield.model import HopfieldEncoder
from rico.domain.hopfield.types import (
    FAMILY64_WIDTH,
    SPLITS,
    HopfieldArrays,
    HopfieldInferenceConfig,
)


def _compute_attention_weights(
    query: torch.Tensor,
    memory_embedding: torch.Tensor,
    config: HopfieldInferenceConfig,
    is_fit_split: bool,
    num_fit_rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calculate normalized continuous Hopfield attention weights over memory keys."""
    similarities = query @ memory_embedding.T
    if is_fit_split:
        rows = torch.arange(num_fit_rows, device=device)
        similarities[rows, rows] = -1.0e9

    selected = torch.topk(
        similarities,
        k=min(config.topk, similarities.shape[1]),
        dim=1,
    )

    if config.adaptive_uncertainty_enabled:
        max_sim = selected.values.max(dim=1, keepdim=True).values
        gate = torch.sigmoid(config.adaptive_kappa * (config.adaptive_theta - max_sim))
        tau = (
            config.adaptive_tau_min
            + (config.adaptive_tau_max - config.adaptive_tau_min) * gate
        )
        weights = torch.softmax(selected.values / tau, dim=1)
    else:
        weights = torch.softmax(selected.values / config.temperature, dim=1)

    dense_weights = torch.zeros_like(similarities)
    dense_weights.scatter_(1, selected.indices, weights)
    return weights, dense_weights, similarities


def _apply_dual_space_projection(
    raw_hop: torch.Tensor,
    coefficient_prediction: torch.Tensor,
    query: torch.Tensor,
    memory_embedding: torch.Tensor,
    arrays: HopfieldArrays,
    config: HopfieldInferenceConfig,
    split: str,
    device: torch.device,
) -> torch.Tensor:
    """Project latent basis predictions back to gene space if decoder is available."""
    if not (
        config.dual_space_enabled
        and hasattr(arrays, "response_decoder")
        and arrays.response_decoder is not None
    ):
        return raw_hop

    decoder = torch.as_tensor(arrays.response_decoder, device=device)
    basis_pred = coefficient_prediction @ decoder.T
    sims_all = query @ memory_embedding.T
    if split == "fit":
        rows_m = torch.arange(arrays.feature[split].shape[0], device=device)
        sims_all[rows_m, rows_m] = -1.0e9
    max_sim_query = sims_all.max(dim=1, keepdim=True).values
    mu = config.dual_space_base_weight + config.dual_space_ood_weight * torch.sigmoid(
        1.0 * (config.dual_space_thresh - max_sim_query)
    )
    return (1.0 - mu) * raw_hop + mu * basis_pred


def _apply_prior_fusion(
    prediction: torch.Tensor,
    query: torch.Tensor,
    memory_features: torch.Tensor,
    memory_values: torch.Tensor,
    memory_embedding: torch.Tensor,
    arrays: HopfieldArrays,
    config: HopfieldInferenceConfig,
    split: str,
    device: torch.device,
) -> torch.Tensor:
    """Apply confidence-gated biological multiplex graph diffusion prior fusion."""
    if not (config.prior_fusion_enabled and arrays.feature_dim >= 128):
        return prediction

    prior_slice = slice(
        config.prior_feature_start
        if config.prior_feature_start is not None
        else arrays.feature_dim - FAMILY64_WIDTH,
        config.prior_feature_end
        if config.prior_feature_end is not None
        else arrays.feature_dim,
    )
    prior_fit = memory_features[:, prior_slice]
    prior_query = torch.as_tensor(arrays.feature[split][:, prior_slice], device=device)
    i_mat = torch.eye(prior_fit.shape[1], device=device)
    prior_target = (
        torch.as_tensor(arrays.coefficient["fit"], device=device, dtype=prior_fit.dtype)
        if config.prior_prediction_space == "coefficient"
        else memory_values
    )
    w_ridge = torch.linalg.solve(
        prior_fit.T @ prior_fit + config.prior_ridge_lambda * i_mat,
        prior_fit.T @ prior_target,
    )
    prior_pred = prior_query @ w_ridge
    if config.prior_prediction_space == "coefficient":
        decoder = torch.as_tensor(
            arrays.response_decoder,
            device=device,
            dtype=prior_pred.dtype,
        )
        prior_pred = prior_pred @ decoder.T
    if split == "hold":
        prior_pred = prior_pred + torch.as_tensor(
            arrays.gene_shift["hold"], device=device
        )
    prior_similarity = (
        functional.normalize(prior_query, p=2, dim=1)
        @ functional.normalize(prior_fit, p=2, dim=1).T
    )
    if split == "fit":
        rows = torch.arange(prior_similarity.shape[0], device=device)
        prior_similarity[rows, rows] = -1.0e9
    max_sim_query = prior_similarity.max(dim=1, keepdim=True).values
    blend_gate = config.prior_blend_weight * torch.sigmoid(
        config.prior_blend_thresh - max_sim_query
    )
    return (1.0 - blend_gate) * prediction + blend_gate * prior_pred


def _ridge_leave_one_out_prediction(
    features: torch.Tensor,
    target: torch.Tensor,
    ridge: float,
) -> torch.Tensor:
    """Return linear ridge leave-one-out predictions for training rows."""
    eye = torch.eye(features.shape[1], device=features.device, dtype=features.dtype)
    smoother = torch.linalg.solve(features.T @ features + ridge * eye, features.T)
    fitted = features @ (smoother @ target)
    leverage = (features * smoother.T).sum(dim=1, keepdim=True)
    return target - (target - fitted) / torch.clamp(1.0 - leverage, min=1.0e-6)


def _apply_residual_correction(
    prediction: torch.Tensor,
    memory_features: torch.Tensor,
    memory_values: torch.Tensor,
    memory_query_embedding: torch.Tensor,
    memory_embedding: torch.Tensor,
    arrays: HopfieldArrays,
    config: HopfieldInferenceConfig,
    split: str,
    device: torch.device,
) -> torch.Tensor:
    """Apply linear residual field correction on continuous Hopfield approximation errors."""
    if not config.residual_correction_enabled:
        return prediction

    if config.residual_correction_mode == "full_composite_loo":
        _, dense_weights, _ = _compute_attention_weights(
            query=memory_query_embedding,
            memory_embedding=memory_embedding,
            config=config,
            is_fit_split=True,
            num_fit_rows=memory_features.shape[0],
            device=device,
        )
        raw_fit = dense_weights @ memory_values
        memory_coefficients = torch.as_tensor(
            arrays.coefficient["fit"],
            device=device,
            dtype=memory_values.dtype,
        )
        coefficient_fit = dense_weights @ memory_coefficients
        composite = _apply_dual_space_projection(
            raw_hop=raw_fit,
            coefficient_prediction=coefficient_fit,
            query=memory_query_embedding,
            memory_embedding=memory_embedding,
            arrays=arrays,
            config=config,
            split="fit",
            device=device,
        )
        prior_slice = slice(
            config.prior_feature_start
            if config.prior_feature_start is not None
            else arrays.feature_dim - FAMILY64_WIDTH,
            config.prior_feature_end
            if config.prior_feature_end is not None
            else arrays.feature_dim,
        )
        prior_features = memory_features[:, prior_slice]
        prior_coefficients = _ridge_leave_one_out_prediction(
            prior_features,
            memory_coefficients,
            config.prior_ridge_lambda,
        )
        decoder = torch.as_tensor(
            arrays.response_decoder,
            device=device,
            dtype=memory_values.dtype,
        )
        prior_fit = prior_coefficients @ decoder.T
        normalized = functional.normalize(prior_features, p=2, dim=1)
        prior_similarity = normalized @ normalized.T
        rows = torch.arange(prior_similarity.shape[0], device=device)
        prior_similarity[rows, rows] = -1.0e9
        max_sim = prior_similarity.max(dim=1, keepdim=True).values
        gate = config.prior_blend_weight * torch.sigmoid(
            config.prior_blend_thresh - max_sim
        )
        residuals_fit = memory_values - ((1.0 - gate) * composite + gate * prior_fit)
    else:
        sims_fit = memory_query_embedding @ memory_embedding.T
        rows_fit = torch.arange(memory_features.shape[0], device=device)
        sims_fit[rows_fit, rows_fit] = -1.0e9
        w_fit = torch.softmax(sims_fit / config.adaptive_tau_min, dim=1)
        residuals_fit = memory_values - (w_fit @ memory_values)
    i_feat = torch.eye(memory_features.shape[1], device=device)
    w_res = torch.linalg.solve(
        memory_features.T @ memory_features + config.residual_ridge_lambda * i_feat,
        memory_features.T @ residuals_fit,
    )
    query_feat = torch.as_tensor(arrays.feature[split], device=device)
    res_pred = query_feat @ w_res
    return prediction + config.residual_weight * res_pred


def _apply_snr_weighting(
    prediction: torch.Tensor,
    memory_values: torch.Tensor,
    config: HopfieldInferenceConfig,
) -> torch.Tensor:
    """Apply soft SNR variance weighting to downweight hyper-variable/noisy gene readouts."""
    if not config.snr_weighting_enabled:
        return prediction

    gene_var = memory_values.var(dim=0, keepdim=True)
    med_var = gene_var.median()
    w_snr = (gene_var / (gene_var + config.snr_alpha * med_var)) ** config.snr_power
    return prediction * w_snr


def predict_raw_gene_readout(
    model: HopfieldEncoder,
    arrays: HopfieldArrays,
    config: HopfieldInferenceConfig,
    *,
    device: torch.device,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, dict[str, float]],
]:
    """Apply continuous Hopfield associative retrieval with dual-space decoding."""
    memory_features = torch.as_tensor(arrays.feature["fit"], device=device)
    memory_values = torch.as_tensor(arrays.matched_delta["fit"], device=device)
    memory_coefficients = torch.as_tensor(arrays.coefficient["fit"], device=device)

    with torch.no_grad():
        memory_embedding = model.encode_key(memory_features)
        memory_query_embedding = model.encode_query(memory_features)

    predictions: dict[str, np.ndarray] = {}
    coefficient_predictions: dict[str, np.ndarray] = {}
    attention: dict[str, dict[str, float]] = {}

    for split in SPLITS:
        with torch.no_grad():
            query = model.encode_query(
                torch.as_tensor(arrays.feature[split], device=device)
            )
            weights = torch.empty((0, 0), device=device)
            dense_weights = torch.empty((0, 0), device=device)

            for step in range(config.iterative_steps):
                weights, dense_weights, _ = _compute_attention_weights(
                    query=query,
                    memory_embedding=memory_embedding,
                    config=config,
                    is_fit_split=(split == "fit"),
                    num_fit_rows=arrays.feature[split].shape[0],
                    device=device,
                )

                if step < config.iterative_steps - 1:
                    retrieved_query = dense_weights @ memory_embedding
                    query = functional.normalize(
                        (1.0 - config.step_blend) * query
                        + config.step_blend * retrieved_query,
                        p=2,
                        dim=-1,
                    )

            raw_hop = dense_weights @ memory_values
            coefficient_prediction = dense_weights @ model.adapt_values(
                memory_coefficients
            )

            prediction = _apply_dual_space_projection(
                raw_hop=raw_hop,
                coefficient_prediction=coefficient_prediction,
                query=query,
                memory_embedding=memory_embedding,
                arrays=arrays,
                config=config,
                split=split,
                device=device,
            )

            if split == "hold":
                prediction = prediction + torch.as_tensor(
                    arrays.gene_shift["hold"], device=device
                )

            prediction = _apply_prior_fusion(
                prediction=prediction,
                query=query,
                memory_features=memory_features,
                memory_values=memory_values,
                memory_embedding=memory_embedding,
                arrays=arrays,
                config=config,
                split=split,
                device=device,
            )

            prediction = _apply_residual_correction(
                prediction=prediction,
                memory_features=memory_features,
                memory_values=memory_values,
                memory_query_embedding=memory_query_embedding,
                memory_embedding=memory_embedding,
                arrays=arrays,
                config=config,
                split=split,
                device=device,
            )

            prediction = _apply_snr_weighting(
                prediction=prediction,
                memory_values=memory_values,
                config=config,
            )

            entropy = -(weights * torch.log(torch.clamp(weights, min=1.0e-8))).sum(
                dim=1
            )

        predictions[split] = prediction.detach().cpu().numpy().astype(np.float32)
        coefficient_predictions[split] = (
            coefficient_prediction.detach().cpu().numpy().astype(np.float32)
        )
        attention[split] = {
            "entropy_mean": float(entropy.mean().detach().cpu()),
            "effective_support_mean": float(torch.exp(entropy).mean().detach().cpu()),
            "max_weight_mean": float(weights.max(dim=1).values.mean().detach().cpu()),
        }

    return predictions, coefficient_predictions, attention
