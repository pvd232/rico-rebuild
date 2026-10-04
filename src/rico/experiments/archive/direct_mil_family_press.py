"""Fixed-design Family64 PRESS diagnostic; does not rebuild the model stack.

This excludes each FIT target from the grouped-ridge coefficient fit only.
The source preprocessing, response SVD/whitening, hyperparameters, teacher,
donor keys, and normalization remain fixed from all FIT rows. Consequently it
is a targeted self-target-dependence test, NOT full upstream cross-fitting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rico.experiments.archive import direct_mil_1500_clean_recovery as base
from rico.experiments.archive.clean_mil_behavior_distill import _fit_standardize
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import (
    Family64Config, _grouped_ridge_predictions, _ridge_penalty_vector,
    load_prior_build,
)

SOURCE = base.EXP / "direct_mil_1500_clean_recovery"
DEFAULT_CACHE = base.EXP / "targeted_architecture_audit/36146908076-1"
SPLITS = ("fit", "tune", "hold")
PARITY_TOL = 2e-3


def quality(pred: np.ndarray, target: np.ndarray) -> dict:
    """Raw whitened response-coordinate prediction quality, not gene PD."""
    p, y = np.asarray(pred, np.float64), np.asarray(target, np.float64)
    pc, yc = p-p.mean(0), y-y.mean(0)
    corr = (pc*yc).sum(0) / np.maximum(
        np.linalg.norm(pc, axis=0)*np.linalg.norm(yc, axis=0), 1e-20)
    mse = np.mean((p-y)**2, axis=0)
    target_var = np.var(y, axis=0)
    return {
        "mse": float(mse.mean()),
        "mean_row_correlation": base.rowcorr_np(p.copy(), y.copy()),
        "mean_axis_correlation": float(corr.mean()),
        "axis_correlation": corr.tolist(), "axis_mse": mse.tolist(),
        "axis_target_variance": target_var.tolist(),
        "axis_prediction_variance": np.var(p, axis=0).tolist(),
        "axis_r2": (1-mse/np.maximum(target_var, 1e-20)).tolist(),
    }


def _fixed_targets(coeff: dict[str, np.ndarray]):
    """Exactly the original FIT-only centered SVD and float32 projection."""
    c = np.asarray(coeff["fit"], np.float64)
    mean = c.mean(0, keepdims=True)
    _, singular, vt = np.linalg.svd(c-mean, full_matrices=False)
    basis = vt[:64].T.astype(np.float32)
    mean = mean.astype(np.float32)
    scale = np.maximum(singular[:64].astype(np.float32)[None, :], 1e-6)
    target = {s: np.asarray(((v.astype(np.float32)-mean)@basis)/scale, np.float32)
              for s, v in coeff.items()}
    return target, basis, mean, scale


def _press(x_np, y_np, penalty_np, device):
    """Exact linear smoother deletion identity with unpenalized intercept."""
    x = torch.as_tensor(x_np, dtype=torch.float64, device=device)
    y = torch.as_tensor(y_np, dtype=torch.float64, device=device)
    penalty = torch.as_tensor(penalty_np, dtype=torch.float64, device=device)
    xc = x-x.mean(0, keepdim=True)
    yc = y-y.mean(0, keepdim=True)
    k = (xc/penalty)@xc.T
    k = .5*(k+k.T)
    a = k + torch.eye(len(x), dtype=x.dtype, device=device)
    chol = torch.linalg.cholesky(a)
    ai = torch.cholesky_inverse(chol)
    # H = J + K(I+K)^-1, J = 11'/n; centered K annihilates J.
    h = 1./len(x) + 1. - ai.diagonal()
    fitted = y-torch.cholesky_solve(yc, chol)
    denominator = 1.-h
    if denominator.min() <= 1e-8:
        raise RuntimeError("PRESS unstable: leverage approaches one")
    press = (fitted-h[:, None]*y)/denominator[:, None]
    beta = (xc.T@torch.cholesky_solve(yc, chol))/penalty[:, None]
    checks = []
    # Confirm deletion identity independently, refitting the intercept and
    # coefficients on n-1 rows in the SAME fixed feature/response coordinates.
    check_rows = (int(h.argmin()), int(h.argmax()))
    for index in check_rows:
        mask = torch.arange(len(x), device=device) != index
        xd, yd = x[mask], y[mask]
        xm, ym = xd.mean(0, keepdim=True), yd.mean(0, keepdim=True)
        xd = xd-xm
        kd = (xd/penalty)@xd.T
        kd = .5*(kd+kd.T)
        kd.diagonal().add_(1.)
        dual = torch.cholesky_solve(yd-ym, torch.linalg.cholesky(kd))
        bd = (xd.T@dual)/penalty[:, None]
        pred = ((x[index:index+1]-xm)@bd+ym)[0]
        error = float((pred-press[index]).abs().max().cpu())
        checks.append({"row": index, "leverage": float(h[index].cpu()),
                       "max_absolute_error": error})
        if error > 1e-8:
            raise RuntimeError(f"PRESS deletion check failed: {checks[-1]}")
    as_np = lambda v: v.detach().cpu().numpy()
    return (as_np(fitted), as_np(press), as_np(h), as_np(beta),
            as_np(x.mean(0, keepdim=True)), as_np(y.mean(0, keepdim=True)), checks)


def build_press(out: Path, *, cache: Path = DEFAULT_CACHE,
                source: Path = SOURCE, device: torch.device | None = None):
    """Return replacement FIT query Family64 (loader coordinates), diagnostics.

    All unchanged TUNE/HOLD query features and all donor-family features should
    come from cache/features.npz. The caller must not use PRESS donor keys.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda")
    base.seed_all(base.SEED)
    axes = base._family_axes()
    paths = {
        "gene_family": base.PROD/"inputs/regenerated/priors/gene_family.npz",
        "ppi_spectral": source/"sources/ppi_spectral.npz",
        "grn_ppr_src": base.GRN_RECOVERY_ROOT/"features/ppi_joung_src.npz",
        "corum": base.PROD/"inputs/regenerated/priors/corum.npz",
    }
    catalog_path = base.PROD/"inputs/regenerated/gene_catalog.json"
    catalog = load_gene_catalog(catalog_path)
    canonical = tuple(g.hgnc_id for g in catalog.genes)
    row = {name: i for i, name in enumerate(canonical)}
    all_ids = np.concatenate([axes[f"hgnc_{s}"] for s in SPLITS])
    selected = np.asarray([row[name] for name in all_ids], np.int64)
    blocks, widths = [], {}
    for name, path in paths.items():
        b = load_prior_build(path, catalog=catalog)
        if tuple(b.hgnc_ids) != canonical:
            raise RuntimeError(f"{name}: catalog axis mismatch")
        a = np.asarray(b.matrix, np.float32)
        blocks.append(a[selected]); widths[name] = a.shape[1]
    raw = np.concatenate(blocks, 1)
    nf, nt, nh = (len(axes[f"perts_{s}"]) for s in SPLITS)
    aug_fit, aug_query = base._clean_standardize(raw[:nf], raw[nf:], widths)
    del blocks, raw
    response_path = base.BASE_ROOT/"response_target_base.npz"
    with np.load(response_path, allow_pickle=False) as z:
        coeff = {}
        for s in ("fit", "tune"):
            np.testing.assert_array_equal(z[f"perts_{s}"].astype(str), axes[f"perts_{s}"])
            coeff[s] = np.asarray(z[f"coefficient_targets_{s}"], np.float32)
    target, basis, target_mean, target_scale = _fixed_targets(coeff)
    config = Family64Config(
        source_names=tuple(paths), dimensions=64,
        penalties={"gene_family": 1., "ppi_spectral": .125,
                   "grn_ppr_src": 1., "corum": 1.},
        ridge_scale=100000., target_mode="direct_whiten_svd64",
        refit_scope="fit_only", compute_device="cuda",
    )
    original = _grouped_ridge_predictions(
        {"fit": aug_fit, "query": aug_query}, {"fit": target["fit"]}, widths, config)
    raw_fit, raw_query = original["fit"], original["query"]
    fit_mean = raw_fit.mean(0, keepdims=True)
    fit_scale = np.maximum(raw_fit.std(0, keepdims=True), 1e-6)
    family_fit = (1.4*(raw_fit-fit_mean)/fit_scale).astype(np.float32)
    family_query = (1.4*(raw_query-fit_mean)/fit_scale).astype(np.float32)
    reproduced = dict(zip(SPLITS, _fit_standardize(
        family_fit, family_query[:nt], family_query[nt:nt+nh])))
    cached = {}
    with np.load(cache/"features.npz", allow_pickle=False) as z:
        for s in SPLITS:
            np.testing.assert_array_equal(z[f"perts_{s}"].astype(str), axes[f"perts_{s}"])
            cached[s] = np.asarray(z[f"input_{s}"][:, :64], np.float32)
    parity = {s: {"max_absolute_error": float(np.max(np.abs(reproduced[s]-cached[s]))),
                  "rms_error": float(np.sqrt(np.mean((reproduced[s]-cached[s])**2)))}
              for s in SPLITS}
    if any(p["max_absolute_error"] > PARITY_TOL for p in parity.values()):
        base.write_json(out/"family_press_parity_failure.json", parity)
        raise RuntimeError(f"Family64 reconstruction failed cached descriptor parity: {parity}")
    fitted64, press, leverage, beta, xm, ym, checks = _press(
        aug_fit[:, :-1], target["fit"], _ridge_penalty_vector(widths, config), device)
    # PRESERVE original all-FIT raw-prediction centering/scaling. Re-estimating
    # these on PRESS would conceal precisely the variance mismatch being tested.
    press_family = np.asarray(1.4*(press-fit_mean)/fit_scale, np.float32)
    _, press_fit, _ = _fit_standardize(family_fit, press_family, family_query[:nt])
    tune64 = ((aug_query[:nt, :-1].astype(np.float64)-xm)@beta+ym)
    hashes = {str(p): base.sha(p) for p in [*paths.values(), catalog_path,
        response_path, cache/"features.npz", source/"stack/family64.npz",
        base.SOURCE_FAMILY_ROOT/"family64.npz", Path(__file__)]}
    diagnostics = {
        "scope": "Fixed-design ridge PRESS only; not full upstream cross-fitting",
        "excluded": "Each FIT row's target in its own ridge coefficient fit",
        "still_all_fit": ["source scaling", "response SVD/whitening",
                          "output scaling", "hyperparameters", "teacher/donor keys"],
        "training_intervention": "Replace FIT query first64 only; donor family and TUNE/HOLD unchanged",
        "source_sha256": hashes, "source_widths": widths,
        "descriptor_parity": parity, "descriptor_parity_tolerance": PARITY_TOL,
        "float64_vs_original_raw_prediction_max_abs": float(np.max(np.abs(fitted64-raw_fit))),
        "press_exact_deletion_checks": checks,
        "leverage_quantiles": {str(q): float(np.quantile(leverage, q))
                               for q in (0., .1, .25, .5, .75, .9, .95, .99, 1.)},
        "effective_degrees_of_freedom_including_intercept": float(leverage.sum()),
        "fit_in_sample": quality(fitted64, target["fit"]),
        "fit_press": quality(press, target["fit"]),
        "tune_oos": quality(tune64, target["tune"]),
        "query_feature_shift": {
            "rms_original": float(np.sqrt(np.mean(cached["fit"]**2))),
            "rms_press": float(np.sqrt(np.mean(press_fit**2))),
            "rms_change": float(np.sqrt(np.mean((press_fit-cached["fit"])**2))),
            "row_correlation": base.rowcorr_np(press_fit.copy(), cached["fit"].copy()),
        },
    }
    np.savez_compressed(out/"family_press.npz", family_press_fit=press_fit,
        **{f"baseline_identity_{s}": v for s, v in cached.items()},
        **{f"perts_{s}": axes[f"perts_{s}"] for s in SPLITS},
        fit_predictions_raw=fitted64, press_predictions_raw=press,
        tune_predictions_raw=tune64, fit_targets=target["fit"], tune_targets=target["tune"],
        leverage=leverage, fixed_target_basis=basis, fixed_target_mean=target_mean,
        fixed_target_scale=target_scale, original_prediction_mean=fit_mean,
        original_prediction_scale=fit_scale)
    base.write_json(out/"family_press_diagnostics.json", diagnostics)
    print("FAMILY_PRESS", json.dumps({k: diagnostics[k] for k in
          ("descriptor_parity", "leverage_quantiles", "query_feature_shift")}), flush=True)
    print("FAMILY_PRESS_QUALITY", json.dumps({k: {m: diagnostics[k][m] for m in
          ("mse", "mean_row_correlation", "mean_axis_correlation")}
          for k in ("fit_in_sample", "fit_press", "tune_oos")}), flush=True)
    return press_fit, diagnostics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--source", type=Path, default=SOURCE)
    args = p.parse_args()
    build_press(args.out, cache=args.cache, source=args.source)


if __name__ == "__main__":
    main()
