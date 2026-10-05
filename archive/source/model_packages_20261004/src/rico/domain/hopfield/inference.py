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


def _configured_prior_slice(
    arrays: HopfieldArrays, config: HopfieldInferenceConfig
) -> slice:
    """Return the descriptor block configured as the response prior."""
    return slice(
        config.prior_feature_start
        if config.prior_feature_start is not None
        else arrays.feature_dim - FAMILY64_WIDTH,
        config.prior_feature_end
        if config.prior_feature_end is not None
        else arrays.feature_dim,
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
    decoder: torch.Tensor | None = None,
    max_similarity: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project latent basis predictions back to gene space if decoder is available."""
    if not (
        config.dual_space_enabled
        and hasattr(arrays, "response_decoder")
        and arrays.response_decoder is not None
    ):
        return raw_hop

    if decoder is None:
        decoder = torch.as_tensor(arrays.response_decoder, device=device)
    basis_pred = coefficient_prediction @ decoder.T
    if max_similarity is None:
        sims_all = query @ memory_embedding.T
        if split == "fit":
            rows_m = torch.arange(arrays.feature[split].shape[0], device=device)
            sims_all[rows_m, rows_m] = -1.0e9
        max_sim_query = sims_all.max(dim=1, keepdim=True).values
    else:
        max_sim_query = max_similarity
    mu = config.dual_space_base_weight + config.dual_space_ood_weight * torch.sigmoid(
        1.0 * (config.dual_space_thresh - max_sim_query)
    )
    return (1.0 - mu) * raw_hop + mu * basis_pred


def _prepare_prior_fusion(
    memory_features: torch.Tensor,
    memory_values: torch.Tensor,
    arrays: HopfieldArrays,
    config: HopfieldInferenceConfig,
    device: torch.device,
    decoder: torch.Tensor | None,
) -> tuple[slice, torch.Tensor, torch.Tensor | None, torch.Tensor] | None:
    """Fit split-invariant prior state once and retain it on the inference device."""
    if not (config.prior_fusion_enabled and arrays.feature_dim >= 128):
        return None
    prior_slice = _configured_prior_slice(arrays, config)
    prior_fit = memory_features[:, prior_slice]
    prior_target = (
        torch.as_tensor(arrays.coefficient["fit"], device=device, dtype=prior_fit.dtype)
        if config.prior_prediction_space == "coefficient"
        else memory_values
    )
    eye = torch.eye(prior_fit.shape[1], device=device, dtype=prior_fit.dtype)
    w_ridge = torch.linalg.solve(
        prior_fit.T @ prior_fit + config.prior_ridge_lambda * eye,
        prior_fit.T @ prior_target,
    )
    normalized_prior_fit = functional.normalize(prior_fit, p=2, dim=1)
    return prior_slice, w_ridge, decoder, normalized_prior_fit


def _apply_prior_fusion(
    prediction: torch.Tensor,
    query_features: torch.Tensor,
    arrays: HopfieldArrays,
    config: HopfieldInferenceConfig,
    split: str,
    prior_state: tuple[slice, torch.Tensor, torch.Tensor | None, torch.Tensor] | None,
) -> torch.Tensor:
    """Apply confidence-gated prior fusion using one cached FIT ridge solution."""
    if prior_state is None:
        return prediction
    prior_slice, w_ridge, decoder, normalized_prior_fit = prior_state
    prior_query = query_features[:, prior_slice]
    prior_pred = prior_query @ w_ridge
    if config.prior_prediction_space == "coefficient":
        if decoder is None:
            raise ValueError("coefficient prior fusion requires a response decoder")
        prior_pred = prior_pred @ decoder.T
    if split == "hold":
        prior_pred = prior_pred + torch.as_tensor(
            arrays.gene_shift["hold"],
            device=prediction.device,
            dtype=prediction.dtype,
        )
    prior_similarity = (
        functional.normalize(prior_query, p=2, dim=1) @ normalized_prior_fit.T
    )
    if split == "fit":
        rows = torch.arange(prior_similarity.shape[0], device=prediction.device)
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


def _fit_residual_correction(
    memory_features: torch.Tensor,
    memory_values: torch.Tensor,
    memory_coefficients: torch.Tensor,
    memory_embedding: torch.Tensor,
    arrays: HopfieldArrays,
    config: HopfieldInferenceConfig,
    device: torch.device,
    decoder: torch.Tensor | None,
) -> torch.Tensor | None:
    """Fit the split-invariant residual field once on resident FIT tensors."""
    if not config.residual_correction_enabled:
        return None

    if config.residual_correction_mode == "full_composite_loo":
        _, dense_weights, fit_similarities = _compute_attention_weights(
            query=memory_embedding,
            memory_embedding=memory_embedding,
            config=config,
            is_fit_split=True,
            num_fit_rows=memory_features.shape[0],
            device=device,
        )
        raw_fit = dense_weights @ memory_values
        coefficient_fit = dense_weights @ memory_coefficients
        composite = _apply_dual_space_projection(
            raw_hop=raw_fit,
            coefficient_prediction=coefficient_fit,
            query=memory_embedding,
            memory_embedding=memory_embedding,
            arrays=arrays,
            config=config,
            split="fit",
            device=device,
            decoder=decoder,
            max_similarity=fit_similarities.max(dim=1, keepdim=True).values,
        )
        prior_slice = _configured_prior_slice(arrays, config)
        prior_features = memory_features[:, prior_slice]
        prior_coefficients = _ridge_leave_one_out_prediction(
            prior_features,
            memory_coefficients,
            config.prior_ridge_lambda,
        )
        if decoder is None:
            raise ValueError("full composite residual correction requires a decoder")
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
        sims_fit = memory_embedding @ memory_embedding.T
        rows_fit = torch.arange(memory_features.shape[0], device=device)
        sims_fit[rows_fit, rows_fit] = -1.0e9
        w_fit = torch.softmax(sims_fit / config.adaptive_tau_min, dim=1)
        residuals_fit = memory_values - (w_fit @ memory_values)
    correction_slice = _configured_prior_slice(arrays, config)
    correction_fit = memory_features[:, correction_slice]
    eye = torch.eye(correction_fit.shape[1], device=device, dtype=correction_fit.dtype)
    correction_weights = torch.linalg.solve(
        correction_fit.T @ correction_fit + config.residual_ridge_lambda * eye,
        correction_fit.T @ residuals_fit,
    )
    # Keep the cached full-width API while preserving main's configured prior block.
    weights = memory_features.new_zeros((memory_features.shape[1], memory_values.shape[1]))
    weights[correction_slice] = correction_weights
    return weights

def _apply_residual_correction(
    prediction: torch.Tensor,
    query_features: torch.Tensor,
    residual_weights: torch.Tensor | None,
    config: HopfieldInferenceConfig,
) -> torch.Tensor:
    """Apply a cached FIT residual field to one split."""
    if residual_weights is None:
        return prediction
    return prediction + config.residual_weight * (query_features @ residual_weights)


def _snr_weights(
    memory_values: torch.Tensor,
    config: HopfieldInferenceConfig,
) -> torch.Tensor | None:
    """Compute split-invariant gene SNR weights once."""
    if not config.snr_weighting_enabled:
        return None
    gene_var = memory_values.var(dim=0, keepdim=True)
    med_var = gene_var.median()
    return (gene_var / (gene_var + config.snr_alpha * med_var)) ** config.snr_power


def _apply_snr_weighting(
    prediction: torch.Tensor,
    snr_weights: torch.Tensor | None,
) -> torch.Tensor:
    """Apply precomputed soft SNR variance weights."""
    return prediction if snr_weights is None else prediction * snr_weights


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
    """Apply continuous Hopfield retrieval with one resident FIT inference state."""
    split_features = {
        split: torch.as_tensor(arrays.feature[split], device=device)
        for split in SPLITS
    }
    memory_features = split_features["fit"]
    memory_values = torch.as_tensor(arrays.matched_delta["fit"], device=device)
    memory_coefficients = torch.as_tensor(arrays.coefficient["fit"], device=device)
    decoder = (
        torch.as_tensor(
            arrays.response_decoder,
            device=device,
            dtype=memory_values.dtype,
        )
        if arrays.response_decoder is not None
        else None
    )

    with torch.no_grad():
        memory_embedding = model(memory_features)
        prior_state = _prepare_prior_fusion(
            memory_features,
            memory_values,
            arrays,
            config,
            device,
            decoder,
        )
        residual_weights = _fit_residual_correction(
            memory_features,
            memory_values,
            memory_coefficients,
            memory_embedding,
            arrays,
            config,
            device,
            decoder,
        )
        snr_weights = _snr_weights(memory_values, config)

    predictions: dict[str, np.ndarray] = {}
    coefficient_predictions: dict[str, np.ndarray] = {}
    attention: dict[str, dict[str, float]] = {}

    for split in SPLITS:
        with torch.no_grad():
            query_features = split_features[split]
            query = model(query_features)
            weights = torch.empty((0, 0), device=device)
            dense_weights = torch.empty((0, 0), device=device)
            similarities = torch.empty((0, 0), device=device)

            for step in range(config.iterative_steps):
                weights, dense_weights, similarities = _compute_attention_weights(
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
            coefficient_prediction = dense_weights @ memory_coefficients
            prediction = _apply_dual_space_projection(
                raw_hop=raw_hop,
                coefficient_prediction=coefficient_prediction,
                query=query,
                memory_embedding=memory_embedding,
                arrays=arrays,
                config=config,
                split=split,
                device=device,
                decoder=decoder,
                max_similarity=similarities.max(dim=1, keepdim=True).values,
            )
            if split == "hold":
                prediction = prediction + torch.as_tensor(
                    arrays.gene_shift["hold"],
                    device=device,
                    dtype=prediction.dtype,
                )
            prediction = _apply_prior_fusion(
                prediction=prediction,
                query_features=query_features,
                arrays=arrays,
                config=config,
                split=split,
                prior_state=prior_state,
            )
            prediction = _apply_residual_correction(
                prediction,
                query_features,
                residual_weights,
                config,
            )
            prediction = _apply_snr_weighting(prediction, snr_weights)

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
