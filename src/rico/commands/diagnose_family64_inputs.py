"""A/B Testing on Inputs to Family64: Comparing Legacy vs Regenerated Prior Blocks and Targets."""

import sys
import types
from pathlib import Path
from typing import Any
import numpy as np
import torch

# Ensure mocks for non-computation dependencies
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
from rico.identifiers import GeneCatalog
from rico.priors.family64 import (
    Family64Config,
    assemble_family64,
    load_prior_build,
    _family64_source_matrices,
    _standardize_family64_sources,
    _grouped_ridge_predictions,
    _project_family64_features,
    _load_split_identities,
    _load_coefficient_targets,
)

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

def assemble(core, resp, fam):
    desc = _standardize({
        split: np.concatenate([core[split], resp[split]], axis=1)
        for split in SPLITS
    })
    norm_fam = _standardize(fam, scale=1.3)
    return {
        split: np.concatenate([desc[split], norm_fam[split]], axis=1).astype(np.float32)
        for split in SPLITS
    }

class DummyMeasurement:
    def __init__(self, val: float) -> None:
        self.value = val

def dummy_recorder(score: float, epoch: int, step: int) -> DummyMeasurement:
    return DummyMeasurement(score)

def eval_family_candidate(
    name: str,
    family_feat: dict[str, np.ndarray],
    old_core: dict[str, np.ndarray],
    old_resp: dict[str, np.ndarray],
    old_coeff: dict[str, np.ndarray],
    old_matched_delta: dict[str, np.ndarray],
    old_shift: dict[str, np.ndarray],
    old_truth_hold: np.ndarray,
    old_perts: dict[str, np.ndarray],
    old_genes: np.ndarray,
    device: torch.device,
) -> float:
    feat = assemble(old_core, old_resp, family_feat)
    arrays = HopfieldArrays(
        feature=feat,
        coefficient=old_coeff,
        matched_delta=old_matched_delta,
        gene_shift=old_shift,
        perturbations=old_perts,
        genes=old_genes,
        response_decoder=np.zeros((5000, 210), dtype=np.float32),
        response_rotation=np.zeros((210, 210), dtype=np.float32),
        bundle_digest="fam_diag",
        response_target_bundle_id="fam_diag",
        source_digests={},
    )
    model = HopfieldEncoder(arrays.feature_dim, 384, 128).to(device)
    config = HopfieldTrainingConfig(device=device.type)
    ckpt_dir = Path("/Users/machina/Developer/ChatGPT/mantra-rebuild/runs/fam_diag_ckpts") / name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    trained_model, history, opt, best_epoch, _ = train_v1938_encoder(
        model,
        arrays,
        config,
        device=device,
        record_score=dummy_recorder,
        checkpoint_directory=ckpt_dir,
    )
    inf_config = HopfieldInferenceConfig(device=device.type)
    predictions, _, _ = predict_raw_gene_readout(trained_model, arrays, inf_config, device=device)
    score = float(pearson_delta(predictions["hold"], old_truth_hold))
    return score


def custom_family64_build(
    catalog: GeneCatalog,
    all_blocks: dict[str, Any],
    selected_source_names: tuple[str, ...],
    penalties: dict[str, float],
    split_identity_path: Path,
    coefficient_targets_path: Path,
    dimensions: int = 64,
    ridge_scale: float = 10000.0,
    override_coefficients: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Assemble a custom family64 variant from chosen subset of prior blocks and targets."""
    blocks = {k: all_blocks[k] for k in selected_source_names}
    expected_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    labels, split_ids = _load_split_identities(catalog, split_identity_path)
    
    if override_coefficients is not None:
        coefficients = override_coefficients
    else:
        coefficients, _ = _load_coefficient_targets(catalog, coefficient_targets_path)
        
    raw, widths = _family64_source_matrices(expected_ids, blocks, split_ids)
    augmented = _standardize_family64_sources(raw)
    
    cfg = Family64Config(
        dimensions=dimensions,
        source_names=selected_source_names,
        penalties=penalties,
        ridge_scale=ridge_scale,
    )
    predicted = _grouped_ridge_predictions(augmented, coefficients, widths, cfg)
    features = _project_family64_features(predicted, dimensions)
    return {
        "fit": features["fit"],
        "tune": features["tune"],
        "hold": features["hold_proxy"],
    }


def main():
    repo_root = Path("/Users/machina/Developer/ChatGPT/mantra-rebuild")
    old_dir = Path("/Users/machina/Developer/ChatGPT/mantra/experiments/v1938_sota_clean_repro/inputs")
    new_dir = repo_root / "inputs/regenerated"

    device = torch.device("cpu")

    print("Loading base Hopfield environment...")
    old_core = load_rep(old_dir / "core83/features.npz", "core83")
    old_resp = load_rep(old_dir / "response40/features.npz", "response40")
    old_fam = load_rep(old_dir / "family64/features.npz", "family64")
    new_fam = load_rep(new_dir / "family64_noninteraction.npz", "family64")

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

    # Load gene catalog and all 7 individual prior blocks
    catalog = GeneCatalog.model_validate_json((new_dir / "gene_catalog.json").read_text())
    pdir = new_dir / "priors"
    all_7_names = (
        "gene_family",
        "protein_domains",
        "subcellular",
        "corum",
        "pathway_hallmark",
        "ppi_spectral",
        "joung_tfatlas",
    )
    all_blocks = {
        name: load_prior_build(pdir / f"{name}.npz", catalog=catalog)
        for name in all_7_names
    }

    split_path = new_dir / "split_identity.npz"
    coeff_path = new_dir / "coefficient_targets.npz"

    default_penalties = {
        "gene_family": 1.0,
        "protein_domains": 1.0,
        "subcellular": 1.0,
        "corum": 1.0,
        "pathway_hallmark": 1.0,
        "ppi_spectral": 0.25,
        "joung_tfatlas": 1.0,
    }

    tests = []

    # 1. Baselines
    tests.append(("0_legacy_frozen_family64", old_fam, "Legacy frozen family64 (includes interaction PCA + graph ops)"))
    tests.append(("1_regenerated_full_7block", new_fam, "Regenerated canonical family64 (all 7 non-interaction blocks)"))

    # 2. Axis 1: What if we fit the 7 blocks against LEGACY 210D response coefficients?
    fam_7block_legacy_coeff = custom_family64_build(
        catalog=catalog,
        all_blocks=all_blocks,
        selected_source_names=all_7_names,
        penalties=default_penalties,
        split_identity_path=split_path,
        coefficient_targets_path=coeff_path,
        override_coefficients=old_coeff,
    )
    tests.append(("2_7block_fit_on_LEGACY_coeffs", fam_7block_legacy_coeff, "All 7 blocks fit on historical 210D coefficient targets"))

    # 3. Axis 2: Leave-One-Out (Ablation of each block)
    for drop_name in all_7_names:
        kept_names = tuple(n for n in all_7_names if n != drop_name)
        kept_penalties = {n: default_penalties[n] for n in kept_names}
        fam_loo = custom_family64_build(
            catalog=catalog,
            all_blocks=all_blocks,
            selected_source_names=kept_names,
            penalties=kept_penalties,
            split_identity_path=split_path,
            coefficient_targets_path=coeff_path,
        )
        tests.append((f"3_ablate_{drop_name}", fam_loo, f"Ablate {drop_name} (keep other 6 blocks)"))

    # 4. Axis 3: Legacy-Aligned Core Priors (CORUM + PPI_Spectral + Regulatory without Joung)
    legacy_core_names = ("gene_family", "protein_domains", "subcellular", "corum", "pathway_hallmark", "ppi_spectral")
    legacy_core_penalties = {n: default_penalties[n] for n in legacy_core_names}
    fam_no_joung = custom_family64_build(
        catalog=catalog,
        all_blocks=all_blocks,
        selected_source_names=legacy_core_names,
        penalties=legacy_core_penalties,
        split_identity_path=split_path,
        coefficient_targets_path=coeff_path,
    )
    tests.append(("4_legacy_subset_no_joung", fam_no_joung, "Legacy subset: CORUM, PPI_spectral, and Regulatory (omit Joung TF-atlas)"))

    # 5. Axis 4: Only individual blocks (Single-source performance)
    single_sources = ["corum", "ppi_spectral", "protein_domains", "gene_family", "joung_tfatlas"]
    for s_name in single_sources:
        fam_single = custom_family64_build(
            catalog=catalog,
            all_blocks=all_blocks,
            selected_source_names=(s_name,),
            penalties={s_name: default_penalties[s_name]},
            split_identity_path=split_path,
            coefficient_targets_path=coeff_path,
        )
        tests.append((f"5_single_source_{s_name}", fam_single, f"Only {s_name} alone"))

    print("\n" + "=" * 95)
    print(f"{'Condition':<35} | {'Hold PearsonDelta':<18} | {'Delta vs Legacy':<18} | {'Delta vs Full 7-block':<20}")
    print("=" * 95)

    results = []
    legacy_base = None
    regen_base = None

    for name, fam_feat, desc in tests:
        score = eval_family_candidate(
            name, fam_feat, old_core, old_resp, old_coeff, old_matched_delta, old_shift, old_truth_hold, old_perts, old_genes, device
        )
        if legacy_base is None:
            legacy_base = score
        if name == "1_regenerated_full_7block":
            regen_base = score

        d_legacy = score - legacy_base
        d_regen = (score - regen_base) if regen_base is not None else 0.0

        print(f"{name:<35} | {score:<18.6f} | {d_legacy:<+18.6f} | {d_regen:<+20.6f}")
        results.append({
            "condition": name,
            "description": desc,
            "hold_pearson_delta": score,
            "delta_vs_legacy": d_legacy,
            "delta_vs_regen_full": d_regen,
        })

    print("=" * 95)

    out_receipt = repo_root / "runs/family64_input_ab_receipt.json"
    import json
    import time
    out_data = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "legacy_baseline": legacy_base,
        "regenerated_baseline": regen_base,
        "results": results,
    }
    out_receipt.write_text(json.dumps(out_data, indent=2) + "\n")
    print(f"\nSaved detailed receipt to {out_receipt}")

if __name__ == "__main__":
    main()
