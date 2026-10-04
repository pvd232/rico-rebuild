"""Rebuild GEARS 5K label inputs from raw H5AD data.

Context and purpose:
This module runs the retained GEARS 5K builder against
`data/raw/atlas/k562_gwps_essential_atlas_slim.h5ad`. It writes rebuilt files
under `runs/input_regeneration/<run-name>/` and compares rebuilt files with the
checked input files under `inputs/`.

Top-level functions:
`verify_h5ad_x_log1p_cp10k()` samples `X` and confirms that `expm1(X)` sums to
10,000 per sampled cell.
`rebuild_fit_tune_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad()` runs the retained
GEARS 5K builder against the raw atlas and writes
`fit_tune_control_matched_log1p_cp10k_gene_deltas.npz`.
`rebuild_hold_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad()` runs the retained
GEARS 5K builder against the raw atlas and writes
`hold_control_matched_log1p_cp10k_gene_deltas.npz`.
`run_raw_reconstruction()` dispatches one raw-rebuild stage and writes a JSON
report with input hashes, output hashes, and array comparison results.

Example:
`PYTHONPATH=experiments/v1710_frozen_sota_reproducer/src:src python experiments/v1710_frozen_sota_reproducer/scripts/step00_inputs/run_inputs.py regenerate --mode raw-rebuild --stage fit_tune_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad --run-name raw_labels_smoke`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from shared.run_specs import experiment_root, load_yaml_mapping, require_key, resolve_experiment_path
from step00_inputs.strict_input_regeneration import compare_paths, load_npz, sha256_file, write_npz


RAW_SPEC = experiment_root() / "specs/step00_inputs/raw_reconstruction.yaml"
RAW_STAGES = (
    "fit_tune_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad",
    "hold_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad",
)


def repo_root() -> Path:
    """Return the MANTRA repository root from the experiment path."""
    return experiment_root().parents[1]


def raw_stage_order() -> list[str]:
    """Return raw input-reconstruction stages supported by this experiment."""
    return list(RAW_STAGES)


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write one JSON file with sorted keys and a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def write_response_gene_axis(path: Path, genes_json: Path) -> dict[str, Any]:
    """Write the 5,000-gene axis as a `.npy` file for `01_build_gears5k_surface.py`."""
    genes = json.loads(genes_json.read_text(encoding="utf-8"))
    if not isinstance(genes, list) or len(genes) != 5000:
        raise ValueError(f"expected 5000 genes in {genes_json}, observed {type(genes).__name__}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(genes, dtype=object))
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "gene_count": len(genes),
        "first_genes": [str(gene) for gene in genes[:5]],
        "source_json": str(genes_json),
        "source_json_sha256": sha256_file(genes_json),
    }


def verify_h5ad_x_log1p_cp10k(path: Path, *, sample_rows: int) -> dict[str, Any]:
    """Sample `X` and verify that `expm1(X)` sums to 10,000 for each sampled cell."""
    with h5py.File(path, "r") as h5:
        x = h5["X"]
        if not isinstance(x, h5py.Dataset):
            raise TypeError(f"expected dense H5AD X dataset in {path}")
        rows = min(int(sample_rows), int(x.shape[0]))
        sample = np.asarray(x[:rows, :], dtype=np.float64)
        nonzero = sample[sample > 0]
        row_sums = np.expm1(sample).sum(axis=1)
        layers = sorted(list(h5["layers"].keys())) if "layers" in h5 else []
    max_abs_row_sum_error = float(np.max(np.abs(row_sums - 10000.0))) if row_sums.size else 0.0
    noninteger_fraction = float(np.mean(np.abs(nonzero - np.rint(nonzero)) > 1e-6)) if nonzero.size else 0.0
    result = {
        "path": str(path),
        "sha256": sha256_file(path),
        "x_shape": [int(x) for x in sample.shape],
        "sample_rows": int(rows),
        "x_dtype": "float64_sample_from_float32_h5ad",
        "x_min": float(sample.min()) if sample.size else None,
        "x_max": float(sample.max()) if sample.size else None,
        "x_nonzero_noninteger_fraction": noninteger_fraction,
        "expm1_x_row_sum_min": float(row_sums.min()) if row_sums.size else None,
        "expm1_x_row_sum_median": float(np.median(row_sums)) if row_sums.size else None,
        "expm1_x_row_sum_max": float(row_sums.max()) if row_sums.size else None,
        "max_abs_expm1_row_sum_minus_10000": max_abs_row_sum_error,
        "layers": layers,
        "pass": bool(max_abs_row_sum_error <= 0.01 and noninteger_fraction > 0.99),
    }
    if not result["pass"]:
        raise ValueError(f"H5AD X is not verified as log1p-CP10K: {result}")
    return result


def raw_paths(run_name: str) -> dict[str, Path]:
    """Return run-local paths for the raw GEARS fit/tune reconstruction stage."""
    root = experiment_root() / "runs/input_regeneration" / run_name
    raw_outputs = root / "raw_builder_outputs/gears5k"
    return {
        "run_root": root,
        "raw_outputs": raw_outputs,
        "builder_fit_tune": raw_outputs / "GEARS5K_FIT_TUNE_DELTAS.npz",
        "builder_hold": raw_outputs / "GEARS5K_HOLD_DELTAS.npz",
        "builder_splits": raw_outputs / "GEARS5K_SPLITS.npz",
        "builder_source_absent": raw_outputs / "NO_SOURCE_SURFACE.npz",
        "gene_axis_npy": root / "priors/response_program_genes_5k.npy",
        "builder_report": root / "diagnostics/GEARS5K_RAW_H5AD_BUILD_REPORT.json",
        "h5ad_report": root / "diagnostics/H5AD_X_LOG1P_CP10K_CHECK.json",
        "target_fit_tune": root / "inputs/gene_delta_labels/fit_tune_control_matched_log1p_cp10k_gene_deltas.npz",
        "target_hold": root / "inputs/gene_delta_labels/hold_control_matched_log1p_cp10k_gene_deltas.npz",
    }


def builder_environment(spec: dict[str, Any], paths: dict[str, Path]) -> dict[str, str]:
    """Return environment variables used by `01_build_gears5k_surface.py`."""
    raw_atlas = resolve_experiment_path(require_key(spec, "raw_atlas.path"))
    split_order = resolve_experiment_path(require_key(spec, "split_order_json"), repo_root())
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": f"{experiment_root() / 'src'}:{repo_root() / 'src'}:{env.get('PYTHONPATH', '')}",
            "SOTA7_RAW_ATLAS_PATH": str(raw_atlas),
            "SOTA7_RESPONSE_PROGRAM_GENE_LIST_PATH": str(paths["gene_axis_npy"]),
            "SOTA7_GEARS_SPLIT_ORDER_PATH": str(split_order),
            "SOTA7_GEARS_FIT_TUNE_SURFACE_PATH": str(paths["builder_fit_tune"]),
            "SOTA7_GEARS_HOLD_SURFACE_PATH": str(paths["builder_hold"]),
            "SOTA7_GEARS_SPLITS_PATH": str(paths["builder_splits"]),
            "SOTA7_GEARS_SOURCE_SURFACE_PATH": str(paths["builder_source_absent"]),
            "SOTA7_RUNS_BASE_DIR": str(paths["run_root"] / "builder_runs"),
            "SOTA7_RUN_NAME": "gears5k_raw_h5ad",
        }
    )
    return env


def comparison_pass_with_tolerance(comparison: dict[str, Any], *, tolerance_abs: float) -> bool:
    """Return whether one NPZ comparison passes exact or tolerance-based equality."""
    if bool(comparison["pass"]):
        return True
    if not bool(comparison.get("same_keys", False)):
        return False
    for item in comparison.get("arrays", {}).values():
        if not bool(item["same_shape"]) or not bool(item["same_dtype"]):
            return False
        max_abs_diff = item.get("max_abs_diff")
        if max_abs_diff is None:
            if not bool(item["same_values"]):
                return False
        elif float(max_abs_diff) > float(tolerance_abs):
            return False
    return True


def rebuild_fit_tune_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad(run_name: str) -> dict[str, Any]:
    """Run the cloned GEARS builder against raw H5AD and compare fit/tune labels."""
    spec = load_yaml_mapping(RAW_SPEC)
    paths = raw_paths(run_name)
    raw_atlas = resolve_experiment_path(require_key(spec, "raw_atlas.path"))
    genes_json = resolve_experiment_path(require_key(spec, "gene_axis_json"), repo_root())
    cached_fit_tune = resolve_experiment_path(require_key(spec, "cached_inputs.fit_tune_control_matched_log1p_cp10k_gene_deltas"))
    builder_script = experiment_root() / require_key(spec, "builders.gears5k_raw_h5ad.script")
    sample_rows = int(require_key(spec, "raw_atlas.verification_sample_rows"))
    tolerance_abs = float(require_key(spec, "builders.gears5k_raw_h5ad.compare_tolerance_abs"))

    h5ad_report = verify_h5ad_x_log1p_cp10k(raw_atlas, sample_rows=sample_rows)
    write_json(paths["h5ad_report"], h5ad_report)
    gene_axis_report = write_response_gene_axis(paths["gene_axis_npy"], genes_json)
    paths["raw_outputs"].mkdir(parents=True, exist_ok=True)

    command = [sys.executable, str(builder_script), "--execute", "--out", str(paths["builder_report"])]
    completed = subprocess.run(
        command,
        cwd=repo_root(),
        env=builder_environment(spec, paths),
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        write_json(
            paths["run_root"] / "diagnostics/GEARS5K_RAW_H5AD_BUILD_FAILURE.json",
            {
                "command": command,
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            },
        )
        raise RuntimeError(f"raw GEARS builder failed with code {completed.returncode}; see {paths['run_root'] / 'diagnostics'}")

    write_npz(paths["target_fit_tune"], load_npz(paths["builder_fit_tune"]))
    comparison = compare_paths(paths["target_fit_tune"], cached_fit_tune)
    tolerance_pass = comparison_pass_with_tolerance(comparison, tolerance_abs=tolerance_abs)
    builder_report = json.loads(paths["builder_report"].read_text(encoding="utf-8"))
    return {
        "stage": "fit_tune_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad",
        "mode": "raw-rebuild",
        "command": command,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "h5ad_check": h5ad_report,
        "gene_axis": gene_axis_report,
        "builder_report": builder_report,
        "written": [str(paths["target_fit_tune"])],
        "comparisons": [comparison],
        "compare_tolerance_abs": tolerance_abs,
        "pass": bool(tolerance_pass),
    }


def rebuild_hold_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad(run_name: str) -> dict[str, Any]:
    """Run the cloned GEARS builder against raw H5AD and compare hold labels."""
    spec = load_yaml_mapping(RAW_SPEC)
    paths = raw_paths(run_name)
    raw_atlas = resolve_experiment_path(require_key(spec, "raw_atlas.path"))
    genes_json = resolve_experiment_path(require_key(spec, "gene_axis_json"), repo_root())
    cached_hold = resolve_experiment_path(require_key(spec, "cached_inputs.hold_control_matched_log1p_cp10k_gene_deltas"))
    builder_script = experiment_root() / require_key(spec, "builders.gears5k_raw_h5ad.script")
    sample_rows = int(require_key(spec, "raw_atlas.verification_sample_rows"))
    tolerance_abs = float(require_key(spec, "builders.gears5k_raw_h5ad.compare_tolerance_abs"))

    h5ad_report = verify_h5ad_x_log1p_cp10k(raw_atlas, sample_rows=sample_rows)
    write_json(paths["h5ad_report"], h5ad_report)
    gene_axis_report = write_response_gene_axis(paths["gene_axis_npy"], genes_json)
    paths["raw_outputs"].mkdir(parents=True, exist_ok=True)

    command = [sys.executable, str(builder_script), "--execute", "--out", str(paths["builder_report"])]
    completed = subprocess.run(
        command,
        cwd=repo_root(),
        env=builder_environment(spec, paths),
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        write_json(
            paths["run_root"] / "diagnostics/GEARS5K_RAW_H5AD_BUILD_FAILURE.json",
            {
                "command": command,
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            },
        )
        raise RuntimeError(f"raw GEARS builder failed with code {completed.returncode}; see {paths['run_root'] / 'diagnostics'}")

    write_npz(paths["target_hold"], load_npz(paths["builder_hold"]))
    comparison = compare_paths(paths["target_hold"], cached_hold)
    tolerance_pass = comparison_pass_with_tolerance(comparison, tolerance_abs=tolerance_abs)
    builder_report = json.loads(paths["builder_report"].read_text(encoding="utf-8"))
    return {
        "stage": "hold_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad",
        "mode": "raw-rebuild",
        "command": command,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "h5ad_check": h5ad_report,
        "gene_axis": gene_axis_report,
        "builder_report": builder_report,
        "written": [str(paths["target_hold"])],
        "comparisons": [comparison],
        "compare_tolerance_abs": tolerance_abs,
        "pass": bool(tolerance_pass),
    }


def run_raw_reconstruction(stages: list[str], run_name: str) -> Path:
    """Run raw-rebuild stages and write `INPUT_REGENERATION_REPORT.json`."""
    reports: list[dict[str, Any]] = []
    for stage in stages:
        if stage == "fit_tune_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad":
            reports.append(rebuild_fit_tune_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad(run_name))
        elif stage == "hold_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad":
            reports.append(rebuild_hold_control_matched_log1p_cp10k_gene_deltas_from_raw_h5ad(run_name))
        else:
            raise KeyError(stage)
    report = {
        "experiment": experiment_root().name,
        "run_name": run_name,
        "mode": "raw-rebuild",
        "stages": reports,
        "status": "pass" if all(item["pass"] for item in reports) else "fail",
    }
    report_path = experiment_root() / "runs/input_regeneration" / run_name / "diagnostics/INPUT_REGENERATION_REPORT.json"
    return write_json(report_path, report)


def main() -> None:
    """Parse CLI arguments and run selected raw-reconstruction stages."""
    parser = argparse.ArgumentParser(description="Run this experiment raw H5AD input reconstruction stages.")
    parser.add_argument("--stage", action="append", choices=RAW_STAGES, required=True)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    report = run_raw_reconstruction(list(args.stage), str(args.run_name))
    print(report)


if __name__ == "__main__":
    main()
