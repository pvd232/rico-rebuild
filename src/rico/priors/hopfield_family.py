"""FIT-only grouped ridge in the selected Hopfield response-coordinate frame."""

import numpy as np
import torch


def fit_response_family(
    blocks,
    fit_coefficients,
    counts,
    penalties,
    *,
    output_scale=1.4,
    ridge_scale=100000.0,
):
    """Fit source scaling, response SVD, ridge, and output scaling from FIT."""
    if ridge_scale <= 0 or output_scale <= 0:
        raise ValueError("Ridge strength and output scale must be positive")
    nf, nt, nh = counts
    widths = {name: values.shape[1] for name, values in blocks.items()}
    if set(widths) != set(penalties) or any(p <= 0 for p in penalties.values()):
        raise ValueError("Every source requires a positive ridge penalty")
    raw = np.concatenate([np.asarray(v, np.float32) for v in blocks.values()], axis=1)
    if raw.shape[0] != nf + nt + nh or fit_coefficients.shape[0] != nf:
        raise ValueError("Feature and FIT response axes differ")
    if not np.isfinite(raw).all() or not np.isfinite(fit_coefficients).all():
        raise ValueError("Nonfinite family fitting input")
    mean = raw[:nf].mean(0, keepdims=True)
    std = raw[:nf].std(0, keepdims=True)
    scale = std.copy()
    cursor = 0
    for width in widths.values():
        local = std[0, cursor : cursor + width]
        rms = float(np.sqrt(np.mean(local.astype(np.float64) ** 2)))
        floor = 1.0 if rms == 0 else max(1e-6, 0.01 * rms)
        scale[0, cursor : cursor + width] = np.maximum(local, floor)
        cursor += width
    standardized = ((raw - mean) / scale).astype(np.float32)
    coefficients = np.asarray(fit_coefficients, np.float64)
    target_mean = coefficients.mean(0, keepdims=True)
    _, singular, vt = np.linalg.svd(coefficients - target_mean, full_matrices=False)
    if vt.shape[0] < 64:
        raise ValueError("At least 64 FIT response directions required")
    basis = vt[:64].T.astype(np.float32)
    target_mean = target_mean.astype(np.float32)
    target_scale = np.maximum(singular[:64].astype(np.float32).reshape(1, 64), 1e-6)
    target = np.asarray(
        ((fit_coefficients.astype(np.float32) - target_mean) @ basis) / target_scale,
        np.float32,
    )
    x = torch.as_tensor(standardized, device="cuda", dtype=torch.float32)
    y = torch.as_tensor(target, device="cuda", dtype=torch.float32)
    xm, ym = x[:nf].mean(0, keepdim=True), y.mean(0, keepdim=True)
    xc = x[:nf] - xm
    penalty = np.concatenate(
        [np.full(widths[n], ridge_scale * penalties[n], np.float32) for n in blocks]
    )
    inv = torch.as_tensor(penalty, device="cuda").reciprocal()
    kernel = (xc * inv.unsqueeze(0)) @ xc.T
    kernel = 0.5 * (kernel + kernel.T)
    kernel.diagonal().add_(1.0)
    dual = torch.cholesky_solve(y - ym, torch.linalg.cholesky(kernel))
    beta = inv.unsqueeze(1) * (xc.T @ dual)
    # Preserve the original FIT versus combined-query GEMM partition.
    prediction_fit = ((x[:nf] - xm) @ beta + ym).cpu().numpy().astype(np.float32)
    prediction_query = ((x[nf:] - xm) @ beta + ym).cpu().numpy().astype(np.float32)
    pm = prediction_fit.mean(0, keepdims=True)
    ps = np.maximum(prediction_fit.std(0, keepdims=True), 1e-6)
    family_fit = np.asarray(output_scale * (prediction_fit - pm) / ps, np.float32)
    family_query = np.asarray(output_scale * (prediction_query - pm) / ps, np.float32)
    family = np.concatenate((family_fit, family_query))
    transform = dict(
        source_mean=mean,
        source_scale=scale,
        ridge_center=xm,
        target_basis=basis,
        target_mean=target_mean,
        target_scale=target_scale,
        target_intercept=ym,
        beta=beta,
        output_mean=pm,
        output_scale=ps,
        output_multiplier=output_scale,
        source_widths=widths,
        penalties=penalties,
        ridge_scale=ridge_scale,
        fit_only=True,
    )
    return family, transform
