"""Run complete factorial A/B isolation matrix between historical and regenerated Hopfield inputs."""

from __future__ import annotations

import hashlib
import json
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure mocks for non-computation dependencies if running in minimal python env
for mod in ["anndata", "pandas", "scanpy", "scanpy.pp", "scanpy.tl"]:
    if mod not in sys.modules:
        m = types.ModuleType(mod)
        m.__spec__ = types.SimpleNamespace(origin="mock", submodule_search_locations=[])
        if mod == "pandas":
            m.DataFrame = object
            m.Series = object
        elif mod == "anndata":
            m.AnnData = object
        sys.modules[mod] = m

import numpy as np
import torch

from rico.eval.metrics import pearson_delta
from rico.domain.k562.hopfield import (
    HopfieldArrays,
    HopfieldEncoder,
    HopfieldInferenceConfig,
    HopfieldTrainingConfig,
    SPLITS,
    _standardize,
    predict_raw_gene_readout,
    train_v1938_encoder,
)


def file_sha256(path: Path) -> str:
    """Compute sha256 of file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_rep(path: Path, prefix: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {
            "fit": np.asarray(z[f"{prefix}_fit"], dtype=np.float32),
            "tune": np.asarray(z[f"{prefix}_tune"], dtype=np.float32),
            "hold": np.asarray(
                z[f"{prefix}_hold_proxy" if f"{prefix}_hold_proxy" in z else f"{prefix}_hold"],
                dtype=np.float32,
            ),
        }


def assemble_feature(
    core: dict[str, np.ndarray],
    response: dict[str, np.ndarray],
    family: dict[str, np.ndarray],
    *,
    slice_core_to: int | None = None,
) -> dict[str, np.ndarray]:
    c = {
        k: v[:, :slice_core_to] if slice_core_to is not None else v
        for k, v in core.items()
    }
    descriptor = _standardize({
        split: np.concatenate([c[split], response[split]], axis=1)
        for split in SPLITS
    })
    norm_family = _standardize(family, scale=1.3)
    return {
        split: np.concatenate([descriptor[split], norm_family[split]], axis=1).astype(np.float32)
        for split in SPLITS
    }


class DummyMeasurement:
    def __init__(self, val: float) -> None:
        self.value = val


def dummy_recorder(score: float, epoch: int, step: int) -> DummyMeasurement:
    return DummyMeasurement(score)


def run_condition(
    *,
    name: str,
    feature: dict[str, np.ndarray],
    coefficient: dict[str, np.ndarray],
    matched_delta: dict[str, np.ndarray],
    gene_shift: dict[str, np.ndarray],
    truth_hold: np.ndarray,
    perts: dict[str, np.ndarray],
    genes: np.ndarray,
    ckpt_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    print(f"\n=======================================================")
    print(f"Starting condition: {name} (feature_dim = {feature['fit'].shape[1]})")
    t0 = time.perf_counter()

    arrays = HopfieldArrays(
        feature=feature,
        coefficient=coefficient,
        matched_delta=matched_delta,
        gene_shift=gene_shift,
        perturbations=perts,
        genes=genes,
        response_decoder=np.zeros((5000, 210), dtype=np.float32),
        response_rotation=np.zeros((210, 210), dtype=np.float32),
        bundle_digest="diagnostic",
        response_target_bundle_id="diagnostic",
        source_digests={},
    )

    model = HopfieldEncoder(arrays.feature_dim, 384, 128).to(device)
    config = HopfieldTrainingConfig(device=device.type)

    cond_ckpt = ckpt_dir / name
    trained_model, history, opt, best_epoch, _ = train_v1938_encoder(
        model,
        arrays,
        config,
        device=device,
        record_score=dummy_recorder,
        checkpoint_directory=cond_ckpt,
    )
    train_time = time.perf_counter() - t0

    inf_config = HopfieldInferenceConfig(device=device.type)
    predictions, coeff_preds, attention = predict_raw_gene_readout(
        trained_model,
        arrays,
        inf_config,
        device=device,
    )

    pred_hold = predictions["hold"]
    score = float(pearson_delta(pred_hold, truth_hold))
    total_time = time.perf_counter() - t0

    print(f"Condition '{name}' completed in {total_time:.2f}s:")
    print(f"  Best Epoch: {best_epoch}")
    print(f"  Final Loss: {history[-1]['loss']:.4f}")
    print(f"  Monitor Correlation: {history[-1]['monitor_coeff_rowwise_mean_correlation']:.4f}")
    print(f"  HOLD PEARSON DELTA: {score:.6f}")
    print(f"=======================================================\n")

    return {
        "condition": name,
        "feature_dim": int(feature["fit"].shape[1]),
        "best_epoch": int(best_epoch),
        "final_loss": float(history[-1]["loss"]),
        "final_monitor_corr": float(history[-1]["monitor_coeff_rowwise_mean_correlation"]),
        "hold_pearson_delta": score,
        "train_time_sec": train_time,
        "total_time_sec": total_time,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    old_dir = Path("/Users/machina/Developer/ChatGPT/mantra/experiments/v1938_sota_clean_repro/inputs")
    new_dir = repo_root / "inputs/regenerated"

    print("Loading historical inputs...")
    old_core = load_rep(old_dir / "core83/features.npz", "core83")
    old_resp = load_rep(old_dir / "response40/features.npz", "response40")
    old_fam = load_rep(old_dir / "family64/features.npz", "family64")
    old_features_187 = assemble_feature(old_core, old_resp, old_fam)

    old_coeff_file = np.load(old_dir / "coefficient_targets/fit_tune_ctrl19_matched_response_coefficients.npz", allow_pickle=True)
    old_coeff = {
        "fit": np.asarray(old_coeff_file["C_fit"], dtype=np.float32),
        "tune": np.asarray(old_coeff_file["C_tune"], dtype=np.float32),
    }

    old_truth_file = np.load(old_dir / "gene_delta_labels/fit_tune_ctrl19_matched_log1p_cp10k_gene_deltas.npz", allow_pickle=True)
    old_matched_delta = {
        "fit": np.asarray(old_truth_file["delta_all_fit"], dtype=np.float32),
        "tune": np.asarray(old_truth_file["delta_all_tune"], dtype=np.float32),
    }

    old_shift_file = np.load(old_dir / "gene_shift/features.npz", allow_pickle=True)
    old_shift = {
        "hold": np.asarray(old_shift_file["shift_gene_hold_proxy"], dtype=np.float32)
    }

    old_hold_truth_file = np.load(old_dir / "gene_delta_labels/hold_global_control_log1p_cp10k_gene_deltas.npz", allow_pickle=True)
    old_truth_hold = np.asarray(old_hold_truth_file["delta_all_hold"], dtype=np.float32)

    old_perts = {
        "fit": np.asarray(old_coeff_file["perts_fit"]).astype(str),
        "tune": np.asarray(old_coeff_file["perts_tune"]).astype(str),
        "hold": np.asarray(old_hold_truth_file["perts_hold"]).astype(str),
    }
    old_genes = np.asarray(old_hold_truth_file["genes_hvg"]).astype(str)

    print("Loading regenerated inputs...")
    new_core = load_rep(new_dir / "core83.npz", "core83")
    new_resp = load_rep(new_dir / "response40.npz", "response40")
    new_fam = load_rep(new_dir / "family64_noninteraction.npz", "family64")
    new_features_188 = assemble_feature(new_core, new_resp, new_fam)
    new_features_187 = assemble_feature(new_core, new_resp, new_fam, slice_core_to=83)

    new_bundle_file = np.load(new_dir / "response_target_bundle.npz", allow_pickle=True)
    new_coeff = {
        "fit": np.asarray(new_bundle_file["coefficient_targets_fit"], dtype=np.float32),
        "tune": np.asarray(new_bundle_file["coefficient_targets_tune"], dtype=np.float32),
    }
    new_matched_delta = {
        "fit": np.asarray(new_bundle_file["matched_delta_fit"], dtype=np.float32),
        "tune": np.asarray(new_bundle_file["matched_delta_tune"], dtype=np.float32),
    }
    new_shift = {
        "hold": np.asarray(new_bundle_file["gene_shift_hold"], dtype=np.float32)
    }

    new_truth_file = np.load(new_dir / "global_control_scoring_truth.npz", allow_pickle=True)
    new_truth_hold = np.asarray(new_truth_file["global_delta_hold"], dtype=np.float32)

    new_perts = {
        "fit": np.asarray(new_bundle_file["perts_fit"]).astype(str),
        "tune": np.asarray(new_bundle_file["perts_tune"]).astype(str),
        "hold": np.asarray(new_bundle_file["perts_hold"]).astype(str),
    }
    new_genes = np.asarray(new_truth_file["response_gene_ids"]).astype(str)

    # Verification of scoring truth
    truth_match = np.allclose(old_truth_hold, new_truth_hold, atol=1e-6)
    print(f"Holdout scoring truth equivalence check: {truth_match} (max diff = {np.max(np.abs(old_truth_hold - new_truth_hold)):.2e})")

    device = torch.device("cpu")
    ckpt_dir = repo_root / "runs/causal_isolation_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    conditions = [
        {
            "name": "0_baseline_all_historical",
            "desc": "All historical inputs (expected ~0.58415)",
            "feature": old_features_187,
            "coefficient": old_coeff,
            "matched_delta": old_matched_delta,
            "gene_shift": old_shift,
            "truth_hold": old_truth_hold,
            "perts": old_perts,
            "genes": old_genes,
        },
        {
            "name": "1_swap_values_and_shift_only",
            "desc": "Old features + Old coeffs, but NEW Sinkhorn matched deltas & hold shift",
            "feature": old_features_187,
            "coefficient": old_coeff,
            "matched_delta": new_matched_delta,
            "gene_shift": new_shift,
            "truth_hold": new_truth_hold,
            "perts": old_perts,
            "genes": old_genes,
        },
        {
            "name": "2_swap_coefficients_only",
            "desc": "Old features + Old values, but NEW 210D coefficient training targets",
            "feature": old_features_187,
            "coefficient": new_coeff,
            "matched_delta": old_matched_delta,
            "gene_shift": old_shift,
            "truth_hold": old_truth_hold,
            "perts": old_perts,
            "genes": old_genes,
        },
        {
            "name": "3_swap_features_sliced_187d",
            "desc": "NEW features (sliced to 187D) + Old coeffs + Old values",
            "feature": new_features_187,
            "coefficient": old_coeff,
            "matched_delta": old_matched_delta,
            "gene_shift": old_shift,
            "truth_hold": old_truth_hold,
            "perts": old_perts,
            "genes": old_genes,
        },
        {
            "name": "4_swap_features_full_188d",
            "desc": "NEW features (188D with 20 control programs) + Old coeffs + Old values",
            "feature": new_features_188,
            "coefficient": old_coeff,
            "matched_delta": old_matched_delta,
            "gene_shift": old_shift,
            "truth_hold": old_truth_hold,
            "perts": old_perts,
            "genes": old_genes,
        },
        {
            "name": "5_swap_coeffs_and_values",
            "desc": "Old features + NEW coeffs + NEW values",
            "feature": old_features_187,
            "coefficient": new_coeff,
            "matched_delta": new_matched_delta,
            "gene_shift": new_shift,
            "truth_hold": new_truth_hold,
            "perts": old_perts,
            "genes": old_genes,
        },
        {
            "name": "6_all_regenerated",
            "desc": "All newly regenerated inputs (expected ~0.5502)",
            "feature": new_features_188,
            "coefficient": new_coeff,
            "matched_delta": new_matched_delta,
            "gene_shift": new_shift,
            "truth_hold": new_truth_hold,
            "perts": new_perts,
            "genes": new_genes,
        },
    ]

    results = []
    baseline_score = None
    for cond in conditions:
        res = run_condition(
            name=cond["name"],
            feature=cond["feature"],
            coefficient=cond["coefficient"],
            matched_delta=cond["matched_delta"],
            gene_shift=cond["gene_shift"],
            truth_hold=cond["truth_hold"],
            perts=cond["perts"],
            genes=cond["genes"],
            ckpt_dir=ckpt_dir,
            device=device,
        )
        res["description"] = cond["desc"]
        if baseline_score is None:
            baseline_score = res["hold_pearson_delta"]
        res["delta_from_baseline"] = res["hold_pearson_delta"] - baseline_score
        results.append(res)

    print("\n" + "=" * 80)
    print("FACTORIAL A/B ISOLATION RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Condition':<32} | {'FeatDim':<7} | {'Hold PearsonDelta':<18} | {'Delta vs Baseline':<18}")
    print("-" * 80)
    for r in results:
        print(f"{r['condition']:<32} | {r['feature_dim']:<7} | {r['hold_pearson_delta']:<18.6f} | {r['delta_from_baseline']:<+18.6f}")
    print("=" * 80)

    receipt_path = repo_root / "runs/causal_drop_isolation_receipt.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baseline_score": baseline_score,
        "results": results,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nReceipt saved to: {receipt_path}")


if __name__ == "__main__":
    main()
