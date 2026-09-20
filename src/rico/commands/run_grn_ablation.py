"""VIPER Ablation: Compare Cleaned Legacy Neural Completion vs Multiplex Closed-Form Graph Diffusion."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from viper.metrics import Measurement

from rico.domain.k562.hopfield import (
    SPLITS,
    HopfieldArrays,
    HopfieldEncoder,
    HopfieldInferenceConfig,
    HopfieldTrainingConfig,
    _standardize,
    predict_raw_gene_readout,
    train_v1938_encoder,
)
from rico.eval.metrics import pearson_delta
from rico.identifiers import GeneCatalog
from rico.priors.family64 import (
    Family64Config,
    PriorBuild,
    PriorBuildMetadata,
    _family64_source_matrices,
    _grouped_ridge_predictions,
    _load_split_identities,
    _project_family64_features,
    _standardize_family64_sources,
    load_prior_build,
)
from rico.priors.graph_diffusion import (
    build_multiplex_adjacency,
    compute_closed_form_ppr,
    compute_closed_form_ripple,
    compute_homology_restart_matrix,
    randomized_svd_projection,
)
from rico.priors.supcon_completion import compute_completed_grn_operators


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
) -> dict[str, np.ndarray]:
    descriptor = _standardize({
        split: np.concatenate([core[split], response[split]], axis=1)
        for split in SPLITS
    })
    norm_family = _standardize(family, scale=1.3)
    return {
        split: np.concatenate([descriptor[split], norm_family[split]], axis=1).astype(np.float32)
        for split in SPLITS
    }


def fit_custom_family64(
    catalog: GeneCatalog,
    blocks: dict[str, PriorBuild],
    penalties: dict[str, float],
    split_identity_path: Path,
    coefficients: dict[str, np.ndarray],
    dimensions: int = 64,
    ridge_scale: float = 10_000.0,
) -> dict[str, np.ndarray]:
    expected_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    _, split_ids = _load_split_identities(catalog, split_identity_path)
    
    cfg = Family64Config(
        dimensions=dimensions,
        source_names=tuple(blocks.keys()),
        penalties=penalties,
        ridge_scale=ridge_scale,
    )
    raw, widths = _family64_source_matrices(expected_ids, blocks, split_ids)
    augmented = _standardize_family64_sources(raw)
    predicted = _grouped_ridge_predictions(augmented, coefficients, widths, cfg)
    features = _project_family64_features(predicted, dimensions)
    return {
        "fit": features["fit"],
        "tune": features["tune"],
        "hold": features["hold_proxy"],
    }


def dummy_recorder(
    value: float, *, epoch: int | None = None, step: int | None = None
) -> Measurement:
    return cast(Measurement, None)


def run_hopfield_benchmark(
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
    print("\n=======================================================")
    print(f"Benchmarking Condition: {name} (Feature Dim: {feature['fit'].shape[1]})")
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
        bundle_digest="ablation",
        response_target_bundle_id="ablation",
        source_digests={},
    )

    dev_type = cast(Literal["cpu", "cuda"], device.type)
    model = HopfieldEncoder(arrays.feature_dim, 384, 128).to(device)
    config = HopfieldTrainingConfig(device=dev_type)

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

    inf_config = HopfieldInferenceConfig(device=dev_type)
    predictions, _, _ = predict_raw_gene_readout(
        trained_model,
        arrays,
        inf_config,
        device=device,
    )

    pred_hold = predictions["hold"]
    score = float(pearson_delta(pred_hold, truth_hold))
    total_time = time.perf_counter() - t0

    print(f"Condition '{name}' Result:")
    print(f"  Best Epoch: {best_epoch}")
    print(f"  Final Loss: {history[-1]['loss']:.4f}")
    print(f"  Holdout Pearson Delta: {score:.6f}")
    print("=======================================================\n")

    return {
        "condition": name,
        "feature_dim": int(feature["fit"].shape[1]),
        "best_epoch": int(best_epoch),
        "final_loss": float(history[-1]["loss"]),
        "hold_pearson_delta": score,
        "train_time_sec": train_time,
        "total_time_sec": total_time,
    }


def make_prior_build_from_matrix(
    catalog: GeneCatalog,
    mat: np.ndarray,
    mask: np.ndarray | None = None,
    prior_id: str = "matrix",
) -> PriorBuild:
    f32_mat = mat.astype(np.float32)
    if mask is None:
        mask = (np.abs(f32_mat).sum(axis=1) > 1e-8)
    bool_mask = mask.astype(bool)
    hgnc_ids = tuple(gene.hgnc_id for gene in catalog.genes)
    metadata = PriorBuildMetadata(
        prior_id=prior_id,
        hgnc_ids=hgnc_ids,
        columns=tuple(f"dim_{i}" for i in range(f32_mat.shape[1])),
        covered_gene_count=int(bool_mask.sum()),
        unresolved_labels=(),
        transformation={},
        matrix_sha256=hashlib.sha256(f32_mat.tobytes()).hexdigest(),
        mask_sha256=hashlib.sha256(bool_mask.tobytes()).hexdigest(),
    )
    return PriorBuild(
        matrix=f32_mat,
        mask=bool_mask,
        hgnc_ids=hgnc_ids,
        metadata=metadata,
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    old_dir = Path("/Users/machina/Developer/ChatGPT/mantra/experiments/v1938_sota_clean_repro/inputs")
    new_dir = repo_root / "inputs/regenerated"
    runs_dir = repo_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = runs_dir / "grn_ablation_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading evaluation harness arrays...")
    core = load_rep(old_dir / "core83/features.npz", "core83")
    resp = load_rep(old_dir / "response40/features.npz", "response40")
    
    coeff_file = np.load(old_dir / "coefficient_targets/fit_tune_ctrl19_matched_response_coefficients.npz", allow_pickle=True)
    coefficients = {
        "fit": np.asarray(coeff_file["C_fit"], dtype=np.float32),
        "tune": np.asarray(coeff_file["C_tune"], dtype=np.float32),
    }

    truth_file = np.load(old_dir / "gene_delta_labels/fit_tune_ctrl19_matched_log1p_cp10k_gene_deltas.npz", allow_pickle=True)
    matched_delta = {
        "fit": np.asarray(truth_file["delta_all_fit"], dtype=np.float32),
        "tune": np.asarray(truth_file["delta_all_tune"], dtype=np.float32),
    }

    shift_file = np.load(old_dir / "gene_shift/features.npz", allow_pickle=True)
    gene_shift = {
        "hold": np.asarray(shift_file["shift_gene_hold_proxy"], dtype=np.float32)
    }

    hold_truth_file = np.load(old_dir / "gene_delta_labels/hold_global_control_log1p_cp10k_gene_deltas.npz", allow_pickle=True)
    truth_hold = np.asarray(hold_truth_file["delta_all_hold"], dtype=np.float32)

    perts = {
        "fit": np.asarray(coeff_file["perts_fit"]).astype(str),
        "tune": np.asarray(coeff_file["perts_tune"]).astype(str),
        "hold": np.asarray(hold_truth_file["perts_hold"]).astype(str),
    }
    genes = np.asarray(hold_truth_file["genes_hvg"]).astype(str)

    catalog = GeneCatalog.model_validate_json((new_dir / "gene_catalog.json").read_text())
    pdir = new_dir / "priors"
    split_path = new_dir / "split_identity.npz"

    print("Loading base canonical prior blocks...")
    base_names = (
        "gene_family",
        "protein_domains",
        "subcellular",
        "corum",
        "pathway_hallmark",
        "ppi_spectral",
    )
    base_blocks = {
        name: load_prior_build(pdir / f"{name}.npz", catalog=catalog)
        for name in base_names
    }
    base_penalties = {
        "gene_family": 1.0,
        "protein_domains": 1.0,
        "subcellular": 1.0,
        "corum": 1.0,
        "pathway_hallmark": 1.0,
        "ppi_spectral": 0.25,
    }

    results = []

    # -------------------------------------------------------------
    # Condition 0: Baseline Clean (fam_7b without explicit GRN operators)
    # -------------------------------------------------------------
    print("\nFitting Condition 0: Canonical Base Priors (fam_7b / no GRN)...")
    fam_base = fit_custom_family64(
        catalog=catalog,
        blocks=base_blocks,
        penalties=base_penalties,
        split_identity_path=split_path,
        coefficients=coefficients,
    )
    feat_base = assemble_feature(core, resp, fam_base)
    res_base = run_hopfield_benchmark(
        name="0_canonical_base_fam7b",
        feature=feat_base,
        coefficient=coefficients,
        matched_delta=matched_delta,
        gene_shift=gene_shift,
        truth_hold=truth_hold,
        perts=perts,
        genes=genes,
        ckpt_dir=ckpt_dir,
        device=device,
    )
    results.append(res_base)

    # -------------------------------------------------------------
    # Condition 1: Cleaned Legacy Rebuild (SupCon + Neural Completion)
    # -------------------------------------------------------------
    print("\nComputing Condition 1: Cleaned SupCon + Neural Completion on Sparse GRN targets...")
    joung_build = load_prior_build(pdir / "joung_tfatlas.npz", catalog=catalog)
    raw_grn_adj = torch.from_numpy(np.abs(joung_build.matrix)).to(device=device, dtype=torch.float32)
    raw_covered_mask = joung_build.mask

    # Compute raw sparse PPR and Ripple on GPU
    raw_ppr_src = compute_closed_form_ppr(raw_grn_adj, alpha=0.15, n_iters=30).detach().cpu().numpy()
    raw_ppr_snk = compute_closed_form_ppr(raw_grn_adj.t(), alpha=0.15, n_iters=30).detach().cpu().numpy()
    raw_ripple = compute_closed_form_ripple(raw_grn_adj, L=4, gamma=0.5).detach().cpu().numpy()

    # Zero out non-covered rows to strictly mimic sparse raw input
    raw_ppr_src[~raw_covered_mask] = 0.0
    raw_ppr_snk[~raw_covered_mask] = 0.0
    raw_ripple[~raw_covered_mask] = 0.0

    gf_matrix = base_blocks["gene_family"].matrix
    pd_matrix = base_blocks["protein_domains"].matrix
    sc_matrix = base_blocks["subcellular"].matrix
    base_feature_all = np.concatenate([gf_matrix, pd_matrix, sc_matrix], axis=1)
    class_labels_all = np.argmax(gf_matrix[:, :8], axis=1)

    gene_symbols = [g.symbol for g in catalog.genes]
    supcon_res = compute_completed_grn_operators(
        gene_list=gene_symbols,
        base_features=base_feature_all,
        class_labels=class_labels_all,
        raw_ppr_src=raw_ppr_src,
        raw_ppr_snk=raw_ppr_snk,
        raw_ripple=raw_ripple,
        covered_mask=raw_covered_mask,
        alpha_ridge=10.0,
        svd_dim=256,
        device=device,
    )

    blocks_supcon = dict(base_blocks)
    blocks_supcon["grn_ppr_src"] = make_prior_build_from_matrix(catalog, supcon_res.ppr_src)
    blocks_supcon["grn_ppr_snk"] = make_prior_build_from_matrix(catalog, supcon_res.ppr_snk)
    blocks_supcon["grn_ripple"] = make_prior_build_from_matrix(catalog, supcon_res.ripple)

    penalties_supcon = dict(base_penalties)
    penalties_supcon["grn_ppr_src"] = 1.0
    penalties_supcon["grn_ppr_snk"] = 1.0
    penalties_supcon["grn_ripple"] = 1.0

    fam_supcon = fit_custom_family64(
        catalog=catalog,
        blocks=blocks_supcon,
        penalties=penalties_supcon,
        split_identity_path=split_path,
        coefficients=coefficients,
    )
    feat_supcon = assemble_feature(core, resp, fam_supcon)
    res_supcon = run_hopfield_benchmark(
        name="1_cleaned_legacy_supcon_completion",
        feature=feat_supcon,
        coefficient=coefficients,
        matched_delta=matched_delta,
        gene_shift=gene_shift,
        truth_hold=truth_hold,
        perts=perts,
        genes=genes,
        ckpt_dir=ckpt_dir,
        device=device,
    )
    results.append(res_supcon)

    # -------------------------------------------------------------
    # Condition 2: Multiplex Closed-Form Diffusion
    # -------------------------------------------------------------
    print("\nComputing Condition 2: Multiplex Closed-Form Graph Diffusion...")
    ppi_spectral_mat = base_blocks["ppi_spectral"].matrix
    ppi_adj = torch.from_numpy(ppi_spectral_mat @ ppi_spectral_mat.T).to(device=device, dtype=torch.float32)
    
    orphan_src = (raw_grn_adj.sum(dim=1) == 0)
    orphan_snk = (raw_grn_adj.sum(dim=0) == 0)
    
    A_multiplex_src = build_multiplex_adjacency(ppi_adj, raw_grn_adj, beta=0.5)
    A_multiplex_snk = build_multiplex_adjacency(ppi_adj.t(), raw_grn_adj.t(), beta=0.5)
    
    restart_src = compute_homology_restart_matrix(gf_matrix, orphan_src, top_k=10, device=device)
    restart_snk = compute_homology_restart_matrix(gf_matrix, orphan_snk, top_k=10, device=device)
    
    diff_ppr_src_dense = compute_closed_form_ppr(A_multiplex_src, alpha=0.15, n_iters=30, restart_matrix=restart_src)
    diff_ppr_src_emb = randomized_svd_projection(diff_ppr_src_dense, dim=256)
    
    diff_ppr_snk_dense = compute_closed_form_ppr(A_multiplex_snk, alpha=0.15, n_iters=30, restart_matrix=restart_snk)
    diff_ppr_snk_emb = randomized_svd_projection(diff_ppr_snk_dense, dim=256)
    
    A_sym = 0.5 * (A_multiplex_src + A_multiplex_src.t())
    diff_ripple_dense = compute_closed_form_ripple(A_sym, L=4, gamma=0.5)
    diff_ripple_emb = randomized_svd_projection(diff_ripple_dense, dim=256)

    blocks_diff = dict(base_blocks)
    blocks_diff["grn_ppr_src"] = make_prior_build_from_matrix(catalog, diff_ppr_src_emb)
    blocks_diff["grn_ppr_snk"] = make_prior_build_from_matrix(catalog, diff_ppr_snk_emb)
    blocks_diff["grn_ripple"] = make_prior_build_from_matrix(catalog, diff_ripple_emb)

    penalties_diff = dict(base_penalties)
    penalties_diff["grn_ppr_src"] = 1.0
    penalties_diff["grn_ppr_snk"] = 1.0
    penalties_diff["grn_ripple"] = 1.0

    fam_diff = fit_custom_family64(
        catalog=catalog,
        blocks=blocks_diff,
        penalties=penalties_diff,
        split_identity_path=split_path,
        coefficients=coefficients,
    )
    feat_diff = assemble_feature(core, resp, fam_diff)
    res_diff = run_hopfield_benchmark(
        name="2_multiplex_closed_form_diffusion",
        feature=feat_diff,
        coefficient=coefficients,
        matched_delta=matched_delta,
        gene_shift=gene_shift,
        truth_hold=truth_hold,
        perts=perts,
        genes=genes,
        ckpt_dir=ckpt_dir,
        device=device,
    )
    results.append(res_diff)

    # -------------------------------------------------------------
    # Summary Report
    # -------------------------------------------------------------
    receipt_path = runs_dir / "grn_ablation_receipt.json"
    receipt_payload = {
        "executed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "results": results,
    }
    with open(receipt_path, "w") as f:
        json.dump(receipt_payload, f, indent=2)
    print(f"\nSaved master ablation receipt to {receipt_path}")
    print("\n================ FINAL ABLATION LEADERBOARD ================")
    for r in results:
        print(f"Condition: {r['condition']:<38} | Pearson Delta: {r['hold_pearson_delta']:.6f} | Train Time: {r['train_time_sec']:.2f}s")
    print("============================================================\n")


if __name__ == "__main__":
    main()
