"""Build FIT-only AdaPert-style DEG supervision from frozen matched residuals.

Declared adaptation: a two-sided one-sample Student t test of each gene's
cell-level matched-control residual, with unadjusted p < .05. AdaPert does
not specify its statistical test. This asset keeps the current response
reference; it is not a biological-replicate differential-expression claim.
No model training and no TUNE/HOLD response rows enter these statistics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.special import stdtr
from scipy.stats import ttest_1samp


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def identity(path: Path) -> dict:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": sha256(path)}


def typed_array_sha256(array: np.ndarray) -> str:
    """Canonical rico.hashing digest, streamed to avoid copying a 5 GB NPY."""
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode())
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode())
    for start in range(0, len(array), 4096):
        block = np.ascontiguousarray(array[start:start + 4096])
        digest.update(memoryview(block).cast("B"))
    return digest.hexdigest()


def ordered_strings_sha256(array: np.ndarray) -> str:
    payload = json.dumps(tuple(array.astype(str).tolist()), ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def two_sided_test(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Each FIT perturbation needs at least two finite cell rows")
    mean = x.mean(axis=0, dtype=np.float64)
    variance = x.var(axis=0, ddof=1, dtype=np.float64)
    se = np.sqrt(variance / len(x))
    statistic = np.zeros_like(mean)
    np.divide(mean, se, out=statistic, where=se > 0)
    constant_nonzero = (se == 0) & (mean != 0)
    statistic[constant_nonzero] = np.copysign(np.inf, mean[constant_nonzero])
    p = 2.0 * stdtr(len(x) - 1, -np.abs(statistic))
    # Constant zero residual is the null itself; scipy instead returns NaN.
    p[(se == 0) & (mean == 0)] = 1.0
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid p values")
    return mean, statistic, p


def build(args: argparse.Namespace) -> dict:
    started = time.time()
    source_metadata = json.loads(args.summary_metadata.read_text())
    # Validate all declared source identities before deriving labels. The file
    # SHA is independent of metadata's project-specific typed-array hash.
    sources = {name: identity(path) for name, path in {
        "cell_residuals": args.cells,
        "summary": args.summary,
        "summary_metadata": args.summary_metadata,
        "response_bundle": args.targets,
        "asset_builder": Path(__file__),
    }.items()}
    with np.load(args.targets, allow_pickle=False) as z:
        fit_perts = z["perts_fit"].astype(str)
        genes = z["response_gene_ids"].astype(str)
        matched_fit = np.asarray(z["matched_delta_fit"], dtype=np.float32)
    if len(np.unique(fit_perts)) != len(fit_perts) or len(np.unique(genes)) != len(genes):
        raise ValueError("Duplicated target axes")
    with np.load(args.summary, allow_pickle=False) as z:
        verified_source_digests = {}
        for name in ("treated_means", "matched_control_means", "residuals"):
            digest = typed_array_sha256(z[name])
            if digest != source_metadata[name + "_sha256"]:
                raise ValueError(f"Source summary array changed: {name}")
            verified_source_digests[name] = digest
        for name in ("perturbation_labels", "split_labels", "response_gene_ids",
                     "residual_cell_ids", "residual_cell_perturbation_labels",
                     "residual_cell_split_labels"):
            digest = ordered_strings_sha256(z[name])
            if digest != source_metadata[name + "_sha256"]:
                raise ValueError(f"Source summary string axis changed: {name}")
            verified_source_digests[name] = digest
        summary_genes = z["response_gene_ids"].astype(str)
        all_perts = z["perturbation_labels"].astype(str)
        all_splits = z["split_labels"].astype(str)
        cells_perts = z["residual_cell_perturbation_labels"].astype(str)
        cells_splits = z["residual_cell_split_labels"].astype(str)
        cell_ids = z["residual_cell_ids"].astype(str)
        fit_rows = np.flatnonzero(all_splits == "fit")
        lookup = {p: int(i) for i, p in zip(fit_rows, all_perts[fit_rows])}
        if len(lookup) != len(fit_rows) or set(lookup) != set(fit_perts):
            raise ValueError("Summary FIT perturbations differ from bundle")
        summary_fit = z["residuals"][[lookup[p] for p in fit_perts]]
    if not np.array_equal(summary_genes, genes):
        raise ValueError("Response gene axis mismatch")
    if not np.array_equal(summary_fit, matched_fit):
        raise ValueError("Summary FIT means do not exactly match frozen bundle")
    if len(np.unique(cell_ids)) != len(cell_ids):
        raise ValueError("Duplicated source cell IDs")
    if len(cells_perts) != len(cells_splits) or len(cell_ids) != len(cells_perts):
        raise ValueError("Cell metadata axes differ")
    residuals = np.load(args.cells, mmap_mode="r", allow_pickle=False)
    expected_shape = (len(cell_ids), len(genes))
    if residuals.shape != expected_shape or residuals.dtype != np.dtype("float32"):
        raise ValueError(f"Unexpected residual matrix {residuals.shape}/{residuals.dtype}")
    residual_digest = typed_array_sha256(residuals)
    if residual_digest != source_metadata["cellwise_residuals_sha256"]:
        raise ValueError("Cell residual values changed relative to producer metadata")
    verified_source_digests["cellwise_residuals"] = residual_digest
    if (source_metadata["residual_cell_count"] != len(cell_ids)
            or source_metadata["fit_perturbation_count"] != len(fit_perts)
            or source_metadata["response_gene_count"] != len(genes)
            or source_metadata["expression_surface"] != "log1p_cp10k"):
        raise ValueError("Source metadata shape or expression surface mismatch")
    fit_indices = np.flatnonzero(cells_splits == "fit")
    if set(cells_perts[fit_indices]) != set(fit_perts):
        raise ValueError("Cell-level FIT perturbations differ from target bundle")
    # Group indices without ever materializing a TUNE/HOLD expression row.
    by_pert = {p: [] for p in fit_perts}
    for index in fit_indices:
        by_pert[cells_perts[index]].append(int(index))
    shape = matched_fit.shape
    if shape != (len(fit_perts), len(genes)) or not np.isfinite(matched_fit).all():
        raise ValueError("Invalid frozen FIT target matrix")
    pvalues = np.empty(shape, dtype=np.float32)
    t_statistics = np.empty(shape, dtype=np.float32)
    deg = np.empty(shape, dtype=np.bool_)
    counts = np.empty(len(fit_perts), dtype=np.int32)
    cell_mean_error = 0.0
    reference_pvalue_error = 0.0
    for row, pert in enumerate(fit_perts):
        indices = np.asarray(by_pert[pert], dtype=np.int64)
        x = np.asarray(residuals[indices], dtype=np.float64)
        mean, statistic, p = two_sided_test(x)
        counts[row] = len(indices)
        error = float(np.max(np.abs(mean - matched_fit[row])))
        cell_mean_error = max(cell_mean_error, error)
        if error > 2e-5:
            raise ValueError(f"Cell mean differs from frozen FIT target: {pert}/{error}")
        if row < 3:
            variable = np.flatnonzero(x.var(axis=0) > 0)[:32]
            expected = ttest_1samp(x[:, variable], popmean=0.0, axis=0).pvalue if len(variable) else np.empty(0)
            ref_error = float(np.max(np.abs(expected - p[variable]))) if len(variable) else 0.0
            reference_pvalue_error = max(reference_pvalue_error, ref_error)
            if ref_error > 1e-12:
                raise ValueError("Statistical formula differs from scipy reference")
        pvalues[row] = p
        t_statistics[row] = statistic
        # Apply threshold to float64 values; storing float32 p cannot flip labels.
        deg[row] = p < .05
        if (row + 1) % 300 == 0:
            print(json.dumps({"computed_fit_perts": row + 1}), flush=True)
    if int(counts.sum()) != len(fit_indices):
        raise ValueError("FIT cells omitted or counted twice")
    nondeg = ~deg
    if not nondeg.any() or not deg.any():
        raise ValueError("Degenerate DEG partition")
    nondeg_std = float(np.std(matched_fit[nondeg], dtype=np.float64, ddof=0))
    if not np.isfinite(nondeg_std) or nondeg_std <= 0:
        raise ValueError("Invalid non-DEG effect standard deviation")
    args.output.mkdir(parents=True, exist_ok=True)
    artifact = args.output / "deg_assets.npz"
    if artifact.exists() or (args.output / "metadata.json").exists():
        raise FileExistsError("Refusing to overwrite an existing statistical artifact")
    np.savez_compressed(
        artifact, perts_fit=fit_perts, gene_ids=genes, deg_mask=deg,
        p_values=pvalues, t_statistics=t_statistics, counts=counts,
        matched_mean=matched_fit, signed_deg_delta=matched_fit * deg,
        huber_delta=np.asarray(nondeg_std, dtype=np.float64),
    )
    per_pert_count = deg.sum(axis=1)
    report = {
        "schema_version": 1,
        "method": "two_sided_one_sample_student_t_on_matched_control_cell_residuals",
        "p_threshold": .05, "multiple_testing_correction": "none",
        "literature": "AdaPert section 3.4, p<.05 statistical DEG supervision",
        "declared_adaptation": "AdaPert does not specify its statistical test. We test FIT cell-level matched-control log1p_cp10k residuals against zero, retaining the frozen coefficient decoder's response reference.",
        "interpretation": "Training supervision labels; cells are treated as independent observations. OT matching uncertainty and biological replicate dependence are not modeled.",
        "response_reference": "frozen per-treated-cell unbalanced-Sinkhorn matched controls",
        "huberdelta_rule": "1.0 * pooled population standard deviation of FIT non-DEG pseudobulk matched effects",
        "nondeg_effect_std": nondeg_std,
        "supervised_splits": ["fit"], "fit_perts": len(fit_perts),
        "fit_cells": int(counts.sum()), "response_genes": len(genes),
        "tune_response_rows_used": 0, "hold_response_rows_used": 0,
        "sources": sources, "source_metadata": source_metadata,
        "verified_source_digests": verified_source_digests,
        "validation": {"summary_to_frozen_target_max_abs": 0.0,
                       "cell_mean_to_frozen_target_max_abs": cell_mean_error,
                       "scipy_reference_pvalue_max_abs": reference_pvalue_error,
                       "response_gene_axis_equal": True,
                       "fit_perturbation_axis_equal": True},
        "deg_count_summary": {"min": int(per_pert_count.min()),
                              "median": float(np.median(per_pert_count)),
                              "max": int(per_pert_count.max()),
                              "mean": float(per_pert_count.mean()),
                              "fraction": float(deg.mean()),
                              "zero_deg_perts": int((per_pert_count == 0).sum()),
                              "all_deg_perts": int((per_pert_count == len(genes)).sum())},
        "cell_count_summary": {"min": int(counts.min()),
                               "median": float(np.median(counts)),
                               "max": int(counts.max())},
        "artifact": identity(artifact),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__},
        "elapsed_seconds": time.time() - started,
    }
    (args.output / "metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DEG_ASSETS_COMPLETE", json.dumps(report, sort_keys=True), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cells", "summary", "summary_metadata", "targets", "output"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
