#!/usr/bin/env python3
"""Install rebuilt Step00 inputs into the experiment input tree.

Context and purpose:
This module owns the Step00 file copy and the global-control label derivation
that converts rebuilt control-matched label files into global-control label
files. The one-command workflow calls this module through
`scripts/step00_inputs/install_rebuilt_inputs.py` after the Step00 rebuild run writes a
run-local `inputs/` directory.

Top-level functions:
`global_control_payload_from_control_matched()` converts one rebuilt
control-matched label NPZ into one global-control label NPZ payload.
`write_global_control_inputs()` writes fit/tune and evaluator-hold global-control
label NPZ files under a rebuilt Step00 input tree.
`install_rebuilt_input_tree()` copies every rebuilt input file into the
experiment `inputs/` directory.
`install_step00_rebuilt_inputs()` runs the global-control derivation, copies the
rebuilt files, and writes a JSON report.
`main()` parses CLI arguments and calls `install_step00_rebuilt_inputs()`.

Example:
`PYTHONPATH=experiments/v1710_frozen_sota_reproducer/src:src python experiments/v1710_frozen_sota_reproducer/scripts/step00_inputs/install_rebuilt_inputs.py --source experiments/v1710_frozen_sota_reproducer/runs/input_regeneration/strict_dag_inputs_20260529T000000Z/inputs --destination experiments/v1710_frozen_sota_reproducer/inputs --report experiments/v1710_frozen_sota_reproducer/runs/input_regeneration/strict_dag_inputs_20260529T000000Z/diagnostics/STEP00_REBUILT_INPUT_INSTALL_REPORT.json`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np


def global_control_payload_from_control_matched(path: Path, split: str) -> dict[str, np.ndarray]:
    """Convert one control-matched label NPZ into one global-control label payload."""
    with np.load(path, allow_pickle=True) as payload:
        out = {key: np.asarray(payload[key]) for key in payload.files}
    eval_ctrl = np.asarray(out["eval_ctrl_mean"], dtype=np.float32).reshape(1, -1)
    if split == "fit_tune":
        for label in ("fit", "tune"):
            treated_mean = np.asarray(out[f"delta_all_{label}"], dtype=np.float32) + np.asarray(
                out[f"mu_ctrl_gene_{label}"], dtype=np.float32
            )
            out[f"delta_all_{label}"] = np.asarray(treated_mean - eval_ctrl, dtype=np.float32)
            out[f"mu_ctrl_gene_{label}"] = np.repeat(eval_ctrl, treated_mean.shape[0], axis=0).astype(np.float32)
    elif split == "eval_hold":
        treated_mean = np.asarray(out["delta_all_hold"], dtype=np.float32) + np.asarray(
            out["mu_ctrl_gene_hold"], dtype=np.float32
        )
        out["delta_all_hold"] = np.asarray(treated_mean - eval_ctrl, dtype=np.float32)
        out["mu_ctrl_gene_hold"] = np.repeat(eval_ctrl, treated_mean.shape[0], axis=0).astype(np.float32)
    else:
        raise ValueError(f"unsupported split: {split}")
    return out


def write_global_control_inputs(input_root: Path) -> list[dict[str, Any]]:
    """Write global-control label files from rebuilt control-matched label files."""
    label_root = input_root / "gene_delta_labels"
    outputs = [
        (
            label_root / "fit_tune_control_matched_log1p_cp10k_gene_deltas.npz",
            label_root / "fit_tune_global_control_log1p_cp10k_gene_deltas.npz",
            "fit_tune",
        ),
        (
            label_root / "hold_control_matched_log1p_cp10k_gene_deltas.npz",
            label_root / "hold_global_control_log1p_cp10k_gene_deltas.npz",
            "eval_hold",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for source, target, split in outputs:
        payload = global_control_payload_from_control_matched(source, split)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **payload)
        rows.append({"source": str(source), "target": str(target), "split": split, "mode": "derived_from_rebuilt_control_matched"})
    return rows


def install_rebuilt_input_tree(source: Path, destination: Path) -> dict[str, Any]:
    """Copy every file from a rebuilt Step00 input tree into the experiment input tree."""
    source = source.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in sorted(path for path in source.rglob("*") if path.is_file()):
        rel = src.relative_to(source)
        dst = destination / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    return {"source": str(source), "destination": str(destination.resolve()), "copied": copied, "skipped": 0}


def install_step00_rebuilt_inputs(source: Path, destination: Path, report: Path) -> Path:
    """Derive global-control labels, install rebuilt Step00 inputs, and write a report."""
    global_control_inputs = write_global_control_inputs(source)
    install_report = install_rebuilt_input_tree(source, destination)
    payload = {
        "status": "completed",
        "source": str(source),
        "destination": str(destination),
        "global_control_inputs": global_control_inputs,
        "input_tree_install": install_report,
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(report, flush=True)
    return report


def main() -> None:
    """Parse CLI arguments and install one rebuilt Step00 input tree."""
    parser = argparse.ArgumentParser(description="Install rebuilt Step00 input files.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    install_step00_rebuilt_inputs(source=args.source, destination=args.destination, report=args.report)


if __name__ == "__main__":
    main()
