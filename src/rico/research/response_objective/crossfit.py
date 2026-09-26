"""Cross-fit the Family64 ridge conditional on fixed preprocessing and target axes.

Only query identities are replaced. This is not nested cross-validation of the
response decoder, SVD, normalization, or donor bank; their identities are pinned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from rico.experiments import direct_mil_1500_clean_recovery as base
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import load_prior_build
from rico.research.architecture_sweep.io import sha, write

from .study import array_sha


def ridge_fit(
    x: Tensor, y: Tensor, penalty: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fit an intercept-unpenalized generalized ridge through its row-space system."""
    xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
    xc = x - xm
    kernel = (xc / penalty) @ xc.T
    system = (kernel + kernel.T) * 0.5 + torch.eye(
        len(x), device=x.device, dtype=x.dtype
    )
    factor = torch.linalg.cholesky(system)
    beta = (xc.T @ torch.cholesky_solve(y - ym, factor)) / penalty[:, None]
    return beta, xm, ym, factor


def crossfit_predictions(x: Tensor, y: Tensor, penalty: Tensor) -> dict[str, Tensor]:
    """Return fitted, exact leave-one-out, and five-fold predictions in fixed axes."""
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 5:
        raise ValueError(
            "Cross-fitting requires aligned matrices and at least five rows"
        )
    if penalty.shape != (x.shape[1],) or not bool((penalty > 0).all()):
        raise ValueError("Every source coordinate needs a positive ridge penalty")
    if not all(bool(torch.isfinite(v).all()) for v in (x, y, penalty)):
        raise ValueError("Nonfinite ridge inputs")
    if x.dtype != torch.float64 or y.dtype != torch.float64:
        raise ValueError("Cross-fit verification requires float64")
    beta, xm, ym, factor = ridge_fit(x, y, penalty)
    fitted = (x - xm) @ beta + ym
    leverage = 1.0 / len(x) + 1.0 - torch.cholesky_inverse(factor).diagonal()
    if bool((1 - leverage <= 1e-8).any()):
        raise ValueError("Unstable leave-one-out denominator")
    loo = (fitted - leverage[:, None] * y) / (1 - leverage[:, None])
    permutation = np.random.default_rng(20260925).permutation(len(x))
    fold_numpy = np.empty(len(x), dtype=np.int64)
    fold_numpy[permutation] = np.arange(len(x)) % 5
    folds = torch.from_numpy(fold_numpy).to(x.device)
    oof = torch.empty_like(y)
    fold_predictions = []
    for fold in range(5):
        train = folds != fold
        b, mx, my, _ = ridge_fit(x[train], y[train], penalty)
        oof[~train] = (x[~train] - mx) @ b + my
        fold_predictions.append((x - mx) @ b + my)
    errors = []
    for index in (int(leverage.argmin()), int(leverage.argmax())):
        train = torch.arange(len(x), device=x.device) != index
        b, mx, my, _ = ridge_fit(x[train], y[train], penalty)
        direct = (x[index : index + 1] - mx) @ b + my
        errors.append((direct[0] - loo[index]).abs().max())
        torch.testing.assert_close(direct[0], loo[index], rtol=1e-8, atol=1e-9)
    return {
        "fitted": fitted,
        "loo": loo,
        "fivefold": oof,
        "fold_predictions": torch.stack(fold_predictions),
        "folds": folds,
        "leverage": leverage,
        "beta": beta,
        "x_mean": xm,
        "y_mean": ym,
        "deletion_errors": torch.stack(errors),
    }


def raw_sources(
    source: Path, data: dict[str, Any]
) -> tuple[NDArray[Any], dict[str, int], dict[str, Any]]:
    """Load the original four corrected priors and enforce the frozen gene order."""
    paths = {
        "gene_family": base.PROD / "inputs/regenerated/priors/gene_family.npz",
        "ppi_spectral": source / "sources/ppi_spectral.npz",
        "grn_ppr_src": base.GRN_RECOVERY_ROOT / "features/ppi_joung_src.npz",
        "corum": base.PROD / "inputs/regenerated/priors/corum.npz",
    }
    expected = {
        "ppi_spectral": "abc154a3df4e9b66d7a97f4b8ad3504f35563f4e7b0914ed33dca216418c5c6f",
        "grn_ppr_src": "6fc3527edf5d81f2d054a8d72c6be886e3c4244a207c4dcc8158a29eecae7421",
    }
    for name, digest in expected.items():
        if sha(paths[name]) != digest:
            raise ValueError("Corrected prior source changed: " + name)
    if (
        sha(source / "stack/family64.npz")
        != "121e48b76ca786b906c94988ad9df47a2ea0655519f96b168eb736d1dbf91c30"
    ):
        raise ValueError("Canonical shared identity changed")
    catalog_path = base.PROD / "inputs/regenerated/gene_catalog.json"
    catalog = load_gene_catalog(catalog_path)
    canonical = tuple(gene.hgnc_id for gene in catalog.genes)
    lookup = {name: i for i, name in enumerate(canonical)}
    with np.load(source / "stack/family64.npz", allow_pickle=False) as z:
        ids = []
        for split, suffix in (("fit", "fit"), ("tune", "tune"), ("hold", "hold_proxy")):
            np.testing.assert_array_equal(z["perts_" + suffix], data["ids_" + split])
            ids.extend(z["hgnc_ids_" + suffix].astype(str).tolist())
    rows = np.asarray([lookup[name] for name in ids], dtype=np.int64)
    parts, widths = [], {}
    for name, path in paths.items():
        block = load_prior_build(path, catalog=catalog)
        if tuple(block.hgnc_ids) != canonical:
            raise ValueError("Prior gene-axis mismatch: " + name)
        parts.append(np.asarray(block.matrix, np.float32)[rows])
        widths[name] = parts[-1].shape[1]
    receipts = {
        str(path): sha(path)
        for path in [*paths.values(), catalog_path, source / "stack/family64.npz"]
    }
    return np.concatenate(parts, axis=1), widths, receipts


def prepare_query_features(
    data: dict[str, Any], parent: Path, out: Path
) -> dict[str, Tensor]:
    """Reconstruct the fixed Family64 ridge and save conditional out-of-fold queries."""
    source = base.EXP / "direct_mil_1500_clean_recovery"
    raw, widths, sources = raw_sources(source, data)
    n, nt = len(data["ids_fit"]), len(data["ids_tune"])
    augmented, query_augmented = base._clean_standardize(raw[:n], raw[n:], widths)
    coefficients = data["coefficient_fit"].cpu().numpy()
    center = coefficients.astype(np.float64).mean(0, keepdims=True)
    _, singular, vt = np.linalg.svd(
        coefficients.astype(np.float64) - center, full_matrices=False
    )
    basis = vt[:64].T.astype(np.float32)
    target_scale = np.maximum(singular[:64].astype(np.float32)[None, :], 1e-6)
    target_mean = center.astype(np.float32)
    target = ((coefficients - target_mean) @ basis) / target_scale
    penalties = np.concatenate(
        [
            np.full(width, 100000.0 * (0.125 if name == "ppi_spectral" else 1.0))
            for name, width in widths.items()
        ]
    )
    x = torch.as_tensor(augmented[:, :-1], dtype=torch.float64, device="cuda")
    y = torch.as_tensor(target, dtype=torch.float64, device="cuda")
    result = crossfit_predictions(x, y, torch.as_tensor(penalties, device="cuda"))
    qx = torch.as_tensor(query_augmented[:, :-1], dtype=torch.float64, device="cuda")
    query_raw = (qx - result["x_mean"]) @ result["beta"] + result["y_mean"]
    fitted = result["fitted"].cpu().numpy().astype(np.float32)
    fit_mean = fitted.mean(0, keepdims=True)
    fit_scale = np.maximum(fitted.std(0, keepdims=True), 1e-6)
    reconstructed = 1.4 * (fitted - fit_mean) / fit_scale
    query_reconstructed = 1.4 * (query_raw.cpu().numpy() - fit_mean) / fit_scale
    comparisons = {
        "fit": reconstructed,
        "tune": query_reconstructed[:nt],
        "hold": query_reconstructed[nt:],
    }
    parity = {
        split: float(np.max(np.abs(value - data["family_" + split].cpu().numpy())))
        for split, value in comparisons.items()
    }
    if max(parity.values()) > 2e-3:
        write(out / "feature_parity_failure.json", parity)
        raise ValueError("Reconstructed ridge differs from pinned identities")
    features = {"in_sample": data["family_fit"].cpu().clone()}
    for name in ("loo", "fivefold"):
        predicted = result[name].cpu().numpy()
        transformed = np.asarray(1.4 * (predicted - fit_mean) / fit_scale, np.float32)
        features["ridge_" + name + "_query"] = torch.from_numpy(transformed)
    diagnostics = {
        "scope": "Conditional ridge cross-fitting; target SVD, preprocessing, output scaling and donors frozen",
        "sources": sources,
        "source_widths": widths,
        "parity_max_abs": parity,
        "parity_tolerance": 0.002,
        "fold_seed": 20260925,
        "folds": 5,
        "parent_dataset": sha(parent / "data.pt"),
        "leverage_quantiles": np.quantile(
            result["leverage"].cpu().numpy(), [0, 0.5, 0.9, 0.99, 1]
        ).tolist(),
        "effective_degrees_of_freedom": float(result["leverage"].sum()),
        "explicit_deletion_max_errors": result["deletion_errors"].cpu().tolist(),
        "features": {},
        "frozen_paths": [
            "response_decoder",
            "response_target_SVD",
            "prior_normalization",
            "output_normalization",
            "donor_family",
            "predicted_shift",
        ],
        "changed_path": "FIT query Family64 only",
    }
    for name, feature in features.items():
        diagnostics["features"][name] = {
            "sha256": array_sha(feature.numpy()),
            "rms": float(feature.square().mean().sqrt()),
            "rms_change": float(
                (feature - features["in_sample"]).square().mean().sqrt()
            ),
            "mean_axis_std": float(feature.std(0, correction=0).mean()),
        }
    diagnostics["ridge_target_mse"] = {
        name: float((result[name] - y).square().mean())
        for name in ("fitted", "loo", "fivefold")
    }
    tune_target = (
        (data["coefficient_tune"].cpu().numpy() - target_mean) @ basis
    ) / target_scale
    diagnostics["ridge_target_mse"]["tune"] = float(
        np.mean((query_raw[:nt].cpu().numpy() - tune_target) ** 2)
    )
    np.savez_compressed(
        out / "crossfit_features.npz",
        **{name: value.numpy() for name, value in features.items()},
        fold_assignment=result["folds"].cpu().numpy(),
        fold_donor_families=np.asarray(
            1.4 * (result["fold_predictions"].cpu().numpy() - fit_mean) / fit_scale,
            np.float32,
        ),
        leverage=result["leverage"].cpu().numpy(),
        target_basis=basis,
        target_mean=target_mean,
        target_scale=target_scale,
        prediction_mean=fit_mean,
        prediction_scale=fit_scale,
    )
    write(out / "crossfit_contract.json", diagnostics)
    print("QUERY_FEATURE_AUDIT", diagnostics, flush=True)
    return features
