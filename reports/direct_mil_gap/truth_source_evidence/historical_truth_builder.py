#!/usr/bin/env python3
"""Build the GEARS 5K split files used by this experiment raw reconstruction.

Context and purpose:
This script writes `GEARS5K_FIT_TUNE_DELTAS.npz`, `GEARS5K_HOLD_DELTAS.npz`,
and `GEARS5K_SPLITS.npz` to the paths returned by `shared.run_inputs`.

When the three shared NPZ files already exist, `--execute` verifies their split
SHA and returns without rereading the raw H5AD. When a source GEARS NPZ is named
by `SOTA7_GEARS_SOURCE_SURFACE_PATH`, this script splits that file. Otherwise it
builds perturbation deltas from the raw H5AD and the locked split list.

Top-level functions:
output_paths returns the shared GEARS files and the run-local report path.
shared_files_ready checks whether all shared GEARS files already exist.
validate_shared_files verifies `GEARS5K_SPLITS.npz` and records file hashes.
write_split_gears_files writes fit/tune labels, hold labels, and split order.
build_gears5k_surface_report writes the GEARS 5K split-file report.
main handles command-line options and prints the report path.

Example:
`PYTHONPATH=experiments/v1710_frozen_sota_reproducer/src:src python experiments/v1710_frozen_sota_reproducer/src/step00_inputs/builders/numbered/01_build_gears5k_surface.py --execute`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parents[4]
REPO_ROOT = Path(__file__).resolve().parents[6]
REPO_SRC_ROOT = REPO_ROOT / "src"
LOCAL_SRC_ROOT = EXPERIMENT_ROOT / "src"
for candidate in (LOCAL_SRC_ROOT, REPO_SRC_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from shared.evaluation.data_access import open_raw_atlas_for_eval, open_split_artifact  # noqa: E402
from shared.io import sha256_file, write_json  # noqa: E402
from shared.paths import file_name, run_root  # noqa: E402
from shared.run_inputs import (  # noqa: E402
    gears_fit_tune_surface_path,
    gears_hold_surface_path,
    gears_source_surface_path,
    gears_splits_path,
    raw_atlas_path,
    response_program_gene_list_path,
)
from mantra.eval.eval import hold_control_matched_payload_from_split_artifact  # noqa: E402
from step00_inputs.builder_parameters import numbered_builder_parameters, shared_parameters  # noqa: E402


PARAMS = numbered_builder_parameters("src/step00_inputs/builders/numbered/01_build_gears5k_surface.py")
SHARED_PARAMS = shared_parameters()
SPLITS = tuple(str(split) for split in SHARED_PARAMS["split_keys"])
CONTROL_VALUE = str(PARAMS["control_value"])
PERT_KEY = str(PARAMS["perturbation_obs_key"])
QC_KEY = str(PARAMS["qc_key"])
LOCKED_GEARS5K_SPLITS_SHA256 = str(PARAMS["locked_gears5k_splits_sha256"])


def load_gears5k_surface_summary(path: Path) -> dict[str, object]:
    """Return a small summary for an existing GEARS 5K NPZ file."""
    with np.load(path, allow_pickle=True) as payload:
        return {
            "path": str(path),
            "keys": sorted(str(key) for key in payload.files),
            "shapes": {str(key): list(np.asarray(payload[key]).shape) for key in payload.files},
        }


def active_data_source_manifest() -> dict[str, object]:
    return {
        "raw_atlas_path": str(raw_atlas_path()),
        "raw_atlas_sha256": sha256_file(raw_atlas_path()),
        "response_gene_list_path": str(response_program_gene_list_path()),
        "split_order_path": str(gears_split_order_path()),
    }


def gears_split_order_path() -> Path:
    raw = os.environ.get("SOTA7_GEARS_SPLIT_ORDER_PATH", "").strip()
    if not raw:
        return REPO_ROOT / "data/contracts/surfaces/gears/5k/split_contract.json"
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def output_paths() -> dict[str, Path]:
    return {
        "fit_tune": gears_fit_tune_surface_path(),
        "hold": gears_hold_surface_path(),
        "splits": gears_splits_path(),
        "report": run_root() / "diagnostics" / file_name("GEARS5K_SURFACE_BUILD", "json"),
    }


def shared_files_ready(paths: dict[str, Path]) -> bool:
    return all(paths[key].exists() for key in ("fit_tune", "hold", "splits"))


def validate_shared_files(paths: dict[str, Path]) -> dict[str, object]:
    observed_split_sha = sha256_file(paths["splits"])
    if observed_split_sha != LOCKED_GEARS5K_SPLITS_SHA256:
        raise ValueError(
            "GEARS 5K split SHA mismatch: "
            f"observed {observed_split_sha}, expected {LOCKED_GEARS5K_SPLITS_SHA256}"
        )
    return {
        "mode": "existing_shared_files",
        "fit_tune": str(paths["fit_tune"]),
        "hold": str(paths["hold"]),
        "splits": str(paths["splits"]),
        "fit_tune_sha256": sha256_file(paths["fit_tune"]),
        "hold_sha256": sha256_file(paths["hold"]),
        "splits_sha256": observed_split_sha,
    }


def save_response_gene_list_once(genes: np.ndarray, *, source: str) -> Path:
    path = response_program_gene_list_path()
    if path.exists():
        return path
    values = np.asarray(genes, dtype=object).astype(str)
    if values.ndim != 1 or int(values.size) != 5000:
        raise ValueError(f"response gene list must have 5000 genes, observed {values.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, values)
    write_json(
        path.with_suffix(".json"),
        {
            "path": str(path),
            "gene_count": int(values.size),
            "source": str(source),
        },
    )
    return path


def load_response_gene_list() -> list[str]:
    path = response_program_gene_list_path()
    if not path.exists():
        raise FileNotFoundError(
            f"missing response gene list {path}; build it once before raw-H5AD GEARS construction"
        )
    genes = np.load(path, allow_pickle=True).astype(str)
    if genes.ndim != 1 or int(genes.size) != 5000:
        raise ValueError(f"response gene list must have 5000 genes, observed {genes.shape}: {path}")
    return genes.tolist()


def write_split_gears_files(source_path: Path, paths: dict[str, Path]) -> dict[str, object]:
    for key in ("fit_tune", "hold", "splits"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
    with open_split_artifact(
        source_path,
        purpose="split GEARS 5K surface into fit+tune and hold files",
        allowed_splits=SPLITS,
        allow_hold=True,
    ) as z:
        genes = np.asarray(z.read_key("genes_hvg"), dtype=object)
        gene_list_path = save_response_gene_list_once(genes, source=f"genes_hvg from {source_path}")
        train_ctrl_mean = np.asarray(z.read_key("train_ctrl_mean"), dtype=np.float32) if "train_ctrl_mean" in z.files else None
        eval_ctrl_mean = np.asarray(z.read_key("eval_ctrl_mean"), dtype=np.float32) if "eval_ctrl_mean" in z.files else None
        split_payload = {f"perts_{split}": np.asarray(z.read_split("perts", split), dtype=object) for split in SPLITS}
        fit_tune_payload = {
            "genes_hvg": genes,
            "perts_fit": split_payload["perts_fit"],
            "perts_tune": split_payload["perts_tune"],
            "delta_all_fit": np.asarray(z.read_split("delta_all", "fit"), dtype=np.float32),
            "delta_all_tune": np.asarray(z.read_split("delta_all", "tune"), dtype=np.float32),
            "valid_all_fit": np.asarray(z.read_split("valid_all", "fit"), dtype=bool) if "valid_all_fit" in z.files else np.ones(split_payload["perts_fit"].shape, dtype=bool),
            "valid_all_tune": np.asarray(z.read_split("valid_all", "tune"), dtype=bool) if "valid_all_tune" in z.files else np.ones(split_payload["perts_tune"].shape, dtype=bool),
            "fit_counts": np.asarray(z.read_key("fit_counts"), dtype=np.int64) if "fit_counts" in z.files else np.zeros(split_payload["perts_fit"].shape, dtype=np.int64),
            "tune_counts": np.asarray(z.read_key("tune_counts"), dtype=np.int64) if "tune_counts" in z.files else np.zeros(split_payload["perts_tune"].shape, dtype=np.int64),
        }
        for split in ("fit", "tune"):
            key = f"mu_ctrl_gene_{split}"
            if key in z.files:
                fit_tune_payload[key] = np.asarray(z.read_key(key), dtype=np.float32)
        hold_payload = hold_control_matched_payload_from_split_artifact(
            z,
            genes=genes,
            perts_hold=split_payload["perts_hold"],
        )
        for payload in (fit_tune_payload, hold_payload):
            if train_ctrl_mean is not None:
                payload["train_ctrl_mean"] = train_ctrl_mean
            if eval_ctrl_mean is not None:
                payload["eval_ctrl_mean"] = eval_ctrl_mean
        np.savez_compressed(paths["fit_tune"], **fit_tune_payload)
        np.savez_compressed(paths["hold"], **hold_payload)
        np.savez_compressed(paths["splits"], **split_payload)
    observed_split_sha = sha256_file(paths["splits"])
    if observed_split_sha != LOCKED_GEARS5K_SPLITS_SHA256:
        raise ValueError(
            "GEARS 5K split SHA mismatch: "
            f"observed {observed_split_sha}, expected {LOCKED_GEARS5K_SPLITS_SHA256}"
        )
    return {
        "fit_tune": str(paths["fit_tune"]),
        "hold": str(paths["hold"]),
        "splits": str(paths["splits"]),
        "fit_tune_sha256": sha256_file(paths["fit_tune"]),
        "hold_sha256": sha256_file(paths["hold"]),
        "splits_sha256": observed_split_sha,
        "response_gene_list": str(gene_list_path),
    }


def _hash_score(label: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{label}".encode("utf-8")).hexdigest()


def deterministic_split(perts: np.ndarray, *, salt: str = "sota7_gears5k_raw_h5ad_v1") -> dict[str, np.ndarray]:
    labels = np.asarray(perts, dtype=str)
    order = np.asarray(sorted(labels.tolist(), key=lambda value: _hash_score(value, salt)), dtype=object)
    expected = {"fit": 1427, "tune": 357, "hold": 273}
    if int(order.shape[0]) != sum(expected.values()):
        raise ValueError(f"expected 2057 perturbations for GEARS split, observed {int(order.shape[0])}")
    return {
        "fit": order[: expected["fit"]],
        "tune": order[expected["fit"] : expected["fit"] + expected["tune"]],
        "hold": order[expected["fit"] + expected["tune"] :],
    }


def locked_split_order(perts: np.ndarray) -> dict[str, np.ndarray]:
    split_path = gears_split_order_path()
    spec = json.loads(split_path.read_text(encoding="utf-8"))
    split_order = {split: np.asarray(spec[split], dtype=object) for split in SPLITS}
    expected = set(np.asarray(perts, dtype=str).tolist())
    observed = set()
    for split in SPLITS:
        observed.update(split_order[split].astype(str).tolist())
    if expected != observed:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ValueError(
            "GEARS 5K split list does not match raw H5AD perturbations: "
            f"missing={missing[:8]} extra={extra[:8]}"
        )
    return split_order


def _stream_mean(loader: object, genes: list[str], rows: np.ndarray, *, batch_size: int | None = None) -> np.ndarray:
    idx = np.asarray(rows, dtype=np.int64)
    batch_size = int(PARAMS["stream_mean_batch_size"]) if batch_size is None else int(batch_size)
    total = np.zeros((len(genes),), dtype=np.float64)
    count = 0
    for start in range(0, int(idx.shape[0]), int(batch_size)):
        batch_idx = idx[start : start + int(batch_size)]
        batch = loader.load_genes_sorted_rows(genes, batch_idx).astype(np.float64)
        total += batch.sum(axis=0)
        count += int(batch.shape[0])
    if count <= 0:
        raise ValueError("cannot compute mean for zero rows")
    return (total / float(count)).astype(np.float32)


def _aggregate_perturbation_means(
    loader: object,
    genes: list[str],
    row_idx: np.ndarray,
    label_idx: np.ndarray,
    label_count: int,
    *,
    batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    sums = np.zeros((int(label_count), len(genes)), dtype=np.float64)
    counts = np.zeros((int(label_count),), dtype=np.int64)
    rows = np.asarray(row_idx, dtype=np.int64)
    labels = np.asarray(label_idx, dtype=np.int64)
    batch_size = int(PARAMS["perturbation_mean_batch_size"]) if batch_size is None else int(batch_size)
    for start in range(0, int(rows.shape[0]), int(batch_size)):
        batch_rows = rows[start : start + int(batch_size)]
        batch_labels = labels[start : start + int(batch_size)]
        batch = loader.load_genes_sorted_rows(genes, batch_rows).astype(np.float64)
        for label in np.unique(batch_labels):
            mask = batch_labels == int(label)
            sums[int(label)] += batch[mask].sum(axis=0)
            counts[int(label)] += int(np.sum(mask))
    means = sums / np.maximum(counts[:, None], 1)
    return means.astype(np.float32), counts


def write_raw_h5ad_gears_files(paths: dict[str, Path]) -> dict[str, object]:
    raw_path = raw_atlas_path()
    genes = load_response_gene_list()
    for key in ("fit_tune", "hold", "splits"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
    with open_raw_atlas_for_eval(
        raw_path,
        purpose="build GEARS 5K perturbation delta files from raw H5AD",
        allowed_splits=SPLITS,
        allow_hold=True,
    ) as loader:
        available = set(np.asarray(loader.var_names, dtype=str).tolist())
        missing = sorted(set(genes) - available)
        if missing:
            raise ValueError(f"raw H5AD is missing {len(missing)} GEARS 5K genes: {missing[:8]}")
        pert_labels = np.asarray(loader.read_obs(PERT_KEY), dtype=str)
        qc = np.asarray(loader.read_obs_values(QC_KEY), dtype=bool)
        is_control = np.asarray(loader.read_obs_values("is_control"), dtype=bool)
        control_rows = np.flatnonzero(is_control & qc).astype(np.int64)
        treated_rows = np.flatnonzero((~is_control) & qc).astype(np.int64)
        treated_labels = pert_labels[treated_rows]
        perts_all = np.asarray(sorted(np.unique(treated_labels).tolist()), dtype=object)
        split_order = locked_split_order(perts_all)
        label_to_idx = {str(label): idx for idx, label in enumerate(perts_all.astype(str).tolist())}
        label_idx = np.asarray([label_to_idx[str(label)] for label in treated_labels.tolist()], dtype=np.int64)
        ctrl_mean = _stream_mean(loader, genes, control_rows)
        pert_means, counts_all = _aggregate_perturbation_means(
            loader,
            genes,
            treated_rows,
            label_idx,
            int(perts_all.shape[0]),
        )
    payloads: dict[str, dict[str, np.ndarray]] = {}
    for split in SPLITS:
        order = np.asarray(split_order[split], dtype=object)
        idx = np.asarray([label_to_idx[str(label)] for label in order.astype(str).tolist()], dtype=np.int64)
        payloads[split] = {
            f"perts_{split}": order,
            f"delta_all_{split}": (pert_means[idx] - ctrl_mean[None, :]).astype(np.float32),
            f"valid_all_{split}": (counts_all[idx] > 0).astype(bool),
            f"{split}_counts": counts_all[idx].astype(np.int64),
            f"mu_ctrl_gene_{split}": np.repeat(ctrl_mean[None, :], int(order.shape[0]), axis=0).astype(np.float32),
        }
    fit_tune_payload = {
        "genes_hvg": np.asarray(genes, dtype=object),
        **payloads["fit"],
        **payloads["tune"],
        "train_ctrl_mean": ctrl_mean.astype(np.float32),
        "eval_ctrl_mean": ctrl_mean.astype(np.float32),
    }
    hold_payload = {
        "genes_hvg": np.asarray(genes, dtype=object),
        **payloads["hold"],
        "train_ctrl_mean": ctrl_mean.astype(np.float32),
        "eval_ctrl_mean": ctrl_mean.astype(np.float32),
    }
    split_payload = {f"perts_{split}": split_order[split] for split in SPLITS}
    np.savez_compressed(paths["fit_tune"], **fit_tune_payload)
    np.savez_compressed(paths["hold"], **hold_payload)
    np.savez_compressed(paths["splits"], **split_payload)
    return {
        "raw_atlas": str(raw_path),
        "raw_atlas_sha256": sha256_file(raw_path),
        "gene_axis": str(response_program_gene_list_path()),
        "gene_axis_sha256": sha256_file(response_program_gene_list_path()),
        "split_order": str(gears_split_order_path()),
        "split_rule": str(gears_split_order_path()),
        "data_source": active_data_source_manifest(),
        "control_mean_rows": int(control_rows.shape[0]),
        "treated_rows": int(treated_rows.shape[0]),
        "fit_tune": str(paths["fit_tune"]),
        "hold": str(paths["hold"]),
        "splits": str(paths["splits"]),
        "fit_tune_sha256": sha256_file(paths["fit_tune"]),
        "hold_sha256": sha256_file(paths["hold"]),
        "splits_sha256": sha256_file(paths["splits"]),
    }


def build_gears5k_surface_report(output_path: str | Path | None = None, *, execute: bool = False) -> Path:
    source_path = gears_source_surface_path()
    paths = output_paths()
    source_exists = source_path.exists()
    surface = load_gears5k_surface_summary(source_path) if source_exists else None
    observed_sha256 = sha256_file(source_path) if source_exists else None
    payload = {
        "status": "ok",
        "construction_mode": "split locked GEARS 5K source NPZ" if source_exists else "build GEARS 5K files from raw H5AD and locked perturbation split list",
        "source": {
            "path": str(source_path),
            "exists": source_exists,
            "observed_sha256": observed_sha256,
        },
        "outputs": {key: str(value) for key, value in paths.items()},
        "raw_h5ad_split_order": str(gears_split_order_path()) if not source_exists else None,
    }
    if surface is not None:
        payload["surface"] = surface
    if execute:
        if shared_files_ready(paths):
            payload["split_files"] = validate_shared_files(paths)
        elif source_exists:
            payload["split_files"] = write_split_gears_files(source_path, paths)
        else:
            payload["split_files"] = write_raw_h5ad_gears_files(paths)
    out = Path(output_path) if output_path is not None else paths["report"]
    return write_json(out, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate the GEARS 5K split files.")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    path = build_gears5k_surface_report(args.out, execute=args.execute)
    print(path)


if __name__ == "__main__":
    main()
