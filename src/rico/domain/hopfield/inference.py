"""Continuous Hopfield associative memory retrieval and dual-space inference."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional

from rico.domain.hopfield.model import HopfieldEncoder
from rico.domain.hopfield.types import (
    SPLITS,
    HopfieldArrays,
    HopfieldInferenceConfig,
)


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
        memory_embedding = model(memory_features)

    predictions: dict[str, np.ndarray] = {}
    coefficient_predictions: dict[str, np.ndarray] = {}
    attention: dict[str, dict[str, float]] = {}

    for split in SPLITS:
        with torch.no_grad():
            query = model(torch.as_tensor(arrays.feature[split], device=device))
            weights = torch.empty((0, 0), device=device)
            dense_weights = torch.empty((0, 0), device=device)

            for step in range(config.iterative_steps):
                similarities = query @ memory_embedding.T
                if split == "fit":
                    rows = torch.arange(arrays.feature[split].shape[0], device=device)
                    similarities[rows, rows] = -1.0e9

                selected = torch.topk(
                    similarities,
                    k=min(config.topk, similarities.shape[1]),
                    dim=1,
                )

                if config.adaptive_uncertainty_enabled:
                    max_sim = selected.values.max(dim=1, keepdim=True).values
                    gate = torch.sigmoid(
                        config.adaptive_kappa * (config.adaptive_theta - max_sim)
                    )
                    tau = (
                        config.adaptive_tau_min
                        + (config.adaptive_tau_max - config.adaptive_tau_min) * gate
                    )
                    weights = torch.softmax(selected.values / tau, dim=1)
                else:
                    weights = torch.softmax(selected.values / config.temperature, dim=1)

                dense_weights = torch.zeros_like(similarities)
                dense_weights.scatter_(1, selected.indices, weights)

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

            # 1. Dual-Space Latent Response Basis Projection
            if (
                config.dual_space_enabled
                and hasattr(arrays, "response_decoder")
                and arrays.response_decoder is not None
            ):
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
                prediction = (1.0 - mu) * raw_hop + mu * basis_pred
            else:
                prediction = raw_hop

            if split == "hold":
                prediction = prediction + torch.as_tensor(
                    arrays.gene_shift["hold"], device=device
                )

            # 2. Confidence-Gated Prior Fusion
            if config.prior_fusion_enabled and arrays.feature_dim >= 128:
                prior_slice = slice(64, 128) if arrays.feature_dim >= 192 else slice(0, 64)
                prior_fit = memory_features[:, prior_slice]
                prior_query = torch.as_tensor(
                    arrays.feature[split][:, prior_slice], device=device
                )
                I_mat = torch.eye(prior_fit.shape[1], device=device)
                W_ridge = torch.linalg.solve(
                    prior_fit.T @ prior_fit + config.prior_ridge_lambda * I_mat,
                    prior_fit.T @ memory_values,
                )
                prior_pred = prior_query @ W_ridge
                if split == "hold":
                    prior_pred = prior_pred + torch.as_tensor(
                        arrays.gene_shift["hold"], device=device
                    )
                max_sim_query = (query @ memory_embedding.T).max(dim=1, keepdim=True).values
                blend_gate = config.prior_blend_weight * torch.sigmoid(
                    1.0 * (config.prior_blend_thresh - max_sim_query)
                )
                prediction = (1.0 - blend_gate) * prediction + blend_gate * prior_pred

            # 3. Continuous Hopfield Residual Field Correction
            if config.residual_correction_enabled:
                sims_fit = memory_embedding @ memory_embedding.T
                rows_fit = torch.arange(memory_features.shape[0], device=device)
                sims_fit[rows_fit, rows_fit] = -1.0e9
                w_fit = torch.softmax(sims_fit / config.adaptive_tau_min, dim=1)
                residuals_fit = memory_values - (w_fit @ memory_values)
                I_feat = torch.eye(memory_features.shape[1], device=device)
                W_res = torch.linalg.solve(
                    memory_features.T @ memory_features + config.residual_ridge_lambda * I_feat,
                    memory_features.T @ residuals_fit,
                )
                query_feat = torch.as_tensor(arrays.feature[split], device=device)
                res_pred = query_feat @ W_res
                prediction = prediction + config.residual_weight * res_pred

            # 4. Soft Signal-to-Noise Ratio (SNR) Variance Regularization
            if config.snr_weighting_enabled:
                gene_var = memory_values.var(dim=0, keepdim=True)
                med_var = gene_var.median()
                w_snr = (
                    gene_var / (gene_var + config.snr_alpha * med_var)
                ) ** config.snr_power
                prediction = prediction * w_snr

            entropy = -(
                weights * torch.log(torch.clamp(weights, min=1.0e-8))
            ).sum(dim=1)

        predictions[split] = prediction.detach().cpu().numpy().astype(np.float32)
        coefficient_predictions[split] = (
            coefficient_prediction.detach().cpu().numpy().astype(np.float32)
        )
        attention[split] = {
            "entropy_mean": float(entropy.mean().detach().cpu()),
            "effective_support_mean": float(
                torch.exp(entropy).mean().detach().cpu()
            ),
            "max_weight_mean": float(
                weights.max(dim=1).values.mean().detach().cpu()
            ),
        }

    return predictions, coefficient_predictions, attention
