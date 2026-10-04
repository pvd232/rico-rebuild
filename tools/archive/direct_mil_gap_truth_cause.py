"""Prove the QC selection change and split its frozen-prediction score effect."""

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from direct_mil_gap_truth_rebuild import sha, summarize, write

from rico.domain.atlas import _mad_bounds, _mitochondrial_gene_mask, _normalize_log1p
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_readout as ro

GCS = "gs://mantra-mlfg-prod-uscentral1-8e7a/rico_gap_inputs/20260926/truth_audit/"


def ensure(name, path, expected):
    if not path.exists():
        subprocess.run(["gcloud", "storage", "cp", GCS + name, str(path)], check=True)
    assert sha(path) == expected, name + " checksum mismatch"


def frozen_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(args):
    assert (
        os.environ.get("GITHUB_ACTIONS")
        and platform.node() == "mantra-rico-l4-regular-2"
    )
    args.out.mkdir(parents=True, exist_ok=False)
    RECON = args.reconstruction
    reconstruction = json.loads((RECON / "truth_reconstruction.json").read_text())
    cache = gap.ROOT / "truth_inputs"
    qcpath = cache / "cell_qc.json"
    ensure(
        "cell_qc.json",
        qcpath,
        "a8fbca96734afc41f7ede80106574024ed65b31ddca4107d5536703fcdd75b84",
    )
    rawpath = Path("/dev/shm/direct_mil_truth/raw_counts.h5ad")
    ensure(
        "K562_essential_raw_singlecell_01.h5ad",
        rawpath,
        "3e5a63a9e892b21029bb55fca4e12517a49aad7af6c14133ca63d12cf68c6cee",
    )
    oldpath = Path("/dev/shm/direct_mil_truth/historical_atlas.h5ad")
    assert (
        sha(oldpath)
        == "51d6c7ecb349d34ec4c0e1bfb44a6d832e4113b26f46a319fc7993c028a5f060"
    )
    record = json.loads(qcpath.read_text())
    with h5py.File(rawpath, "r") as h:
        obs = read_elem(h["obs"])
        var = read_elem(h["var"])
    with h5py.File(oldpath, "r") as h:
        oldobs = read_elem(h["obs"])
        oldvar = read_elem(h["var"])
    assert np.array_equal(obs.index.astype(str), oldobs.index.astype(str))
    lookup = {str(g): i for i, g in enumerate(oldvar["gene_id"])}
    oldcols = np.array([lookup[str(g)] for g in var.index])
    evidence = Path("archive/reports/direct_mil_gap/truth_source_evidence")
    producer = json.loads((evidence / "current_QC_producer_manifest.json").read_text())
    for item in producer["files"]:
        assert sha(evidence / item["saved"]) == item["sha256"]
    frozen_loader = frozen_module(
        "audit_frozen_QC_loader", evidence / "current_QC_producer_loader.py"
    )
    frozen_atlas = frozen_module(
        "audit_frozen_QC_atlas", evidence / "current_QC_producer_atlas.py"
    )
    frozen_atlas.FastH5ADLoader = frozen_loader.FastH5ADLoader
    with frozen_loader.FastH5ADLoader(rawpath) as loader:
        producer_var = pd.DataFrame(index=pd.Index(loader.var_names))
        for field in ("chr", "gene_name", "symbol"):
            if field in loader.var_keys:
                producer_var[field] = loader.read_var_column(field)
    mito = frozen_atlas._mitochondrial_gene_mask(producer_var)
    decoded_mito = _mitochondrial_gene_mask(var)
    metadata_decoding = {
        "executed_mito_gene_count": int(mito.sum()),
        "decoded_mito_gene_count": int(decoded_mito.sum()),
        "executed_gene_name_head": producer_var["gene_name"]
        .astype(str)
        .head(8)
        .tolist(),
        "decoded_gene_name_head": var["gene_name"].astype(str).head(8).tolist(),
    }
    write(args.out / "QC_producer_decoding.json", metadata_decoding)
    n = len(obs)
    totals = np.empty(n, np.float64)
    detected = np.empty(n, np.float64)
    top20 = np.empty(n, np.float64)
    mitopct = np.empty(n, np.float64)
    norm_max = 0.0
    norm_ss = 0.0
    norm_n = 0
    with h5py.File(rawpath, "r") as raw, h5py.File(oldpath, "r") as old:
        for start in range(0, n, 1024):
            stop = min(n, start + 1024)
            x = np.asarray(raw["X"][start:stop, :], np.float32)
            total = x.sum(1, dtype=np.float64)
            totals[start:stop] = total
            detected[start:stop] = np.count_nonzero(x, axis=1)
            top = np.partition(x, x.shape[1] - 20, axis=1)[:, -20:]
            top20[start:stop] = top.sum(1) / total * 100.0
            mitopct[start:stop] = x[:, mito].sum(1) / total * 100.0
            normalized = _normalize_log1p(x, 10000.0)
            reference = np.asarray(old["X"][start:stop, :], np.float32)[:, oldcols]
            diff = normalized.astype(np.float64) - reference
            norm_max = max(norm_max, float(abs(diff).max()))
            norm_ss += float(np.sum(diff * diff))
            norm_n += diff.size
            if start % (1024 * 64) == 0:
                print("RAW_QC", start, n, flush=True)
    metrics = {
        "log1p_total_counts": np.log1p(totals),
        "log1p_detected_genes": np.log1p(detected),
        "top20_count_percent": top20,
        "mitochondrial_percent": mitopct,
    }
    reasons = {
        "mitochondrial_ceiling": mitopct > record["mitochondrial_ceiling_percent"]
    }
    bounds = {}
    for k, v in metrics.items():
        b = frozen_atlas._mad_bounds(
            v, record["median_absolute_deviations"]
        ).model_dump()
        bounds[k] = b
        assert b == record["bounds"][k], k + " QC bounds mismatch"
        reasons[k] = (v < b["lower"]) | (v > b["upper"])
    excluded = np.logical_or.reduce(list(reasons.values()))
    indices = np.flatnonzero(~excluded)
    np.testing.assert_array_equal(indices, np.asarray(record["selected_indices"]))
    np.testing.assert_array_equal(
        obs.index[indices].astype(str), np.asarray(record["selected_cell_ids"])
    )
    with h5py.File(cache / "K562_essential_slim_log1p.h5ad", "r") as h:
        currentobs = read_elem(h["obs"])
    np.testing.assert_array_equal(
        currentobs.index.astype(str), obs.index[indices].astype(str)
    )
    assert (
        sha(gap.base.BASE_ROOT / "global_control_scoring_truth.npz")
        == "cab3e8d540bd9f7f17d32047de896fa4ebe00387efae98277b468995f41cad66"
    )
    assert (
        sha(ro.ROOT / "historical_hold_truth.npz")
        == "30ab233c4563a27afbb8680ca44ead200db1066da1cb6a64c0f7496e8adf1585"
    )
    with np.load(
        gap.base.BASE_ROOT / "global_control_scoring_truth.npz", allow_pickle=False
    ) as z:
        perts = z["perts_hold"].astype(str)
        current_truth = z["global_delta_hold"].copy()
    with np.load(ro.ROOT / "historical_hold_truth.npz", allow_pickle=True) as z:
        oldorder = z["perts_hold"].astype(str)
        oldctrl = z["global_ctrl_mean"].copy()
        oldix = np.array([{p: i for i, p in enumerate(oldorder)}[p] for p in perts])
        oldtruth = z["delta_all_hold"][oldix].copy()
    with np.load(RECON / "reconstructed_means.npz", allow_pickle=False) as z:
        newctrl = z["current"][0].copy()
    # Reconstruct treated means from each authenticated delta and its control mean.
    oldtreated = oldtruth.astype(np.float64) + oldctrl
    newtreated = current_truth.astype(np.float64) + newctrl
    truths = {
        "current_cells": current_truth,
        "historical_treated_current_controls": oldtreated - newctrl,
        "current_treated_historical_controls": newtreated - oldctrl,
        "historical_cells": oldtruth,
    }
    currentpredpath = gap.pinned.ORIGINAL / "runs/aligned_legacy/123460/16/hold.npz"
    assert (
        sha(currentpredpath.parent / "model.pt") == gap.pinned.PINNED_BASELINES[123460]
    )
    with np.load(currentpredpath, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts"].astype(str), perts)
        currentpred = z["gene_delta"].copy()
    historicalpredpath = ro.ROOT / "historical_step03.npz"
    with np.load(historicalpredpath, allow_pickle=True) as z:
        historicalpred = z["pred_hold_proxy"][oldix].copy()
    predictions = {"CURRENT": currentpred, "historical_Step03": historicalpred}
    scores = []
    for model, pred in predictions.items():
        for surface, truth in truths.items():
            scores.append(
                {
                    "frozen_predictions": model,
                    "evaluation_truth": surface,
                    "HOLD_PD": float(gap.panel.pearson_delta(pred, truth)),
                }
            )
    assert abs(scores[0]["HOLD_PD"] - gap.CURRENT) < 1e-12
    assert abs(scores[-1]["HOLD_PD"] - gap.HISTORICAL) < 1e-12
    holdmask = obs["gene"].astype(str).isin(set(perts)).to_numpy()
    ctrlmask = obs["gene"].astype(str).eq("non-targeting").to_numpy()
    failures = {}
    all_reasons = np.stack(list(reasons.values()), axis=1)
    for i, (k, rejected) in enumerate(reasons.items()):
        failures[k] = {
            "all_cells": int(rejected.sum()),
            "HOLD_cells": int((rejected & holdmask).sum()),
            "control_cells": int((rejected & ctrlmask).sum()),
            "sole_reason": int((rejected & (all_reasons.sum(1) == 1)).sum()),
        }
    excluded_frame = obs.loc[excluded, ["gene"]].copy()
    for k, v in metrics.items():
        excluded_frame[k] = v[excluded]
    for k, v in reasons.items():
        excluded_frame["fails_" + k] = v[excluded]
    excluded_frame.to_csv(args.out / "excluded_cells_with_reasons.tsv.gz", sep="\t")
    report = {
        "github_run_id": os.environ["GITHUB_RUN_ID"],
        "source_commit": os.environ["GITHUB_SHA"],
        "inputs": {
            "raw_counts_sha256": sha(rawpath),
            "CURRENT_truth_sha256": sha(
                gap.base.BASE_ROOT / "global_control_scoring_truth.npz"
            ),
            "historical_truth_sha256": sha(ro.ROOT / "historical_hold_truth.npz"),
            "CURRENT_checkpoint_sha256": sha(currentpredpath.parent / "model.pt"),
            "historical_atlas_sha256": sha(oldpath),
            "current_qc_record_sha256": sha(qcpath),
            "reconstruction_report_sha256": sha(RECON / "truth_reconstruction.json"),
            "CURRENT_prediction_sha256": sha(currentpredpath),
            "historical_prediction_sha256": sha(historicalpredpath),
        },
        "QC_selection_indices_exact": True,
        "QC_selected_barcodes_exact": True,
        "raw_cell_axis_matches_historical_exact": True,
        "raw_gene_count": len(var),
        "mitochondrial_genes_in_raw_axis": int(mito.sum()),
        "QC_producer": producer,
        "QC_metadata_decoding": metadata_decoding,
        "current_QC_bounds_exact": True,
        "QC_bounds": bounds,
        "QC_failures_overlapping": failures,
        "excluded_cells": int(excluded.sum()),
        "excluded_HOLD_cells": int((excluded & holdmask).sum()),
        "excluded_control_cells": int((excluded & ctrlmask).sum()),
        "raw_to_historical_log1p_CP10K": {
            "max_absolute": norm_max,
            "rms": float(np.sqrt(norm_ss / norm_n)),
            "elements_compared": norm_n,
        },
        "reconstruction": reconstruction,
        "frozen_prediction_scores": scores,
        "legality": {
            "model_fitting": False,
            "model_or_parameter_selection": False,
            "HOLD_truth_used": "Diagnostic only, predictions pre-existing and hash-frozen",
        },
    }
    write(args.out / "truth_cause_verified.json", report)
    np.savez_compressed(args.out / "counterfactual_truths.npz", perts=perts, **truths)
    (args.out / "cell_qc.json").write_bytes(qcpath.read_bytes())
    print("CAUSE_VERIFIED", json.dumps(report), flush=True)
    write(
        args.out / "runner_verification.json",
        {
            "verified": True,
            "exact_QC_mask_replay": True,
            "scope": "Raw normalization and QC provenance; fixed-prediction truth counterfactuals",
            "github_run_id": os.environ["GITHUB_RUN_ID"],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reconstruction", type=Path, required=True)
    main(p.parse_args())
